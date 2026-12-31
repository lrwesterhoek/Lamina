# Changes of results

Which commit changed which numbers, how large the change is and what to make again, newest first. What is not listed here left
the results as they were, but for the last digits of single precision. New commands and options are not listed either.

## After 17a0763 (28 December 2026)

- **Velocities of `dtfelib.Estimator` from binary Gadget and SWIFT snapshots.** It read the expansion factor a from Gadget's
  HDF5 header only and took a = 1 for binary files and the cosmic time for SWIFT's: velocities and their gradients too large by
  1/√a and dispersions by 1/a (binary; a factor 2 and 4 at a = 0.25). *Redo* what was computed from such snapshots with
  `Estimator`; the grids of DTFE and PS-DTFE are not touched.
- **Explore's velocities and the tables of your own runs on binary Gadget snapshots** took a = 1 (z = 0) in the same way: maps,
  arrows, flow lines, exact zooms, values at a click, and what the tables make of velocity, divergence and cosmic time. The
  redshift, the box, Ω_m, Ω_Λ and h come from the binary header now, also for runs made earlier; the last three were Planck
  2015's. *Redo* their figures and tables.
- **Radii at δ = −0.8 on the unsmoothed density** (`raw08_r_cells` and `raw08rc_r_cells` of `lamina voids`, `basin_r08_mpc` of
  `lamina basins`, `lamina population --size-rv delta08raw`, the presets' circles and spheres): every cell of the sphere counts
  now, not 256 directions. The old ones were 1 to 17% off (rms), up to 54% in one void. *Redo* tables and figures of these
  radii; kept void lists are made again by themselves. R_v, R_eff and the smoothed radii stay.
- **Linear theory of Gadget-4 and SWIFT snapshots** in every table: Ω_b is the snapshot's own now (`/Parameters`,
  `/Cosmology`), no longer Planck 2015's 0.0486 where the header itself has none. The excursion set's void counts, for
  one, move by 2.5% at Ω_b = 0.03. TNG and the runs of `lamina dmo` keep theirs. *Redo* the tables that go into one
  figure together.
- **Explore's flow lines and cluster preset, and the meshes of the caustic skeleton**, for Gadget-4 and SWIFT snapshots
  and dark-matter-only (DMO) runs with another cosmology than Planck 2015's: Ω_m, Ω_Λ, h and w0 are the snapshot's own
  now. At Ω_m = 0.25 and h = 0.7 the preset's R200c was 5% too large and the skeleton's growth factor 3%. *Redo* their
  pictures and meshes.
- **Grids too large for the memory** in `lamina fields`, `phi-voids` and `convergence`: they measure the 2³ block averages now, as
  `lamina voids` did already (`n_grid` halved, `_avg2` in the names): 512³ on 8 GB, 1024³ on 32 GB; on 64 GB from about 1080³ on.
  `fields` and `phi-voids` took the grid's own cells before; `--coarsen 1` still does. *Redo* the tables that go into one figure
  together.
- **The void marks of `plot_phi_delta.py`** are those within half the table's footprint of the plane: about 10 cells instead of 5
  on a 1024³ grid, as before on 512³.
- **`lamina merge` of Gadget-4 snapshots** whose h is in `/Parameters` alone took h = 0.6774 without a word: box, positions and
  masses over the wrong h where the run has another. *Redo* such merged snapshots and their grids.
- **DTFE and PS-DTFE grids**: faster deposits, other last digits. In units of a field's rms: DTFE 1e-11 to 1e-10 (rms), 6e-7
  (one cell); PS-DTFE 1e-9, and 5e-8 (rms), 1e-4 (one cell) where a run took partitions before and goes in one sweep now, also
  with `--interlace`, `--sample-points` or `--flat-mesh` (the values at points are the same bits; in boxes of fewer
  than 250,000 particles they move by up to 1e-12 of the rms, and streams that are equal at a point can change places).
  *Redo* nothing.
- **Standard DTFE's sweep** and the dark matter of `lamina tng-fields` take the particles in groups of 50,000 in every run. The
  free memory chose 50,000 to 200,000 before, so that one command could give two sets of last digits (a quarter of the
  gradient's values and 0.003% of the density's, by at most 4e-8 of the rms). *Redo* nothing.
- **Standard DTFE's sweep of a box with a large empty part** across its edge: which of its tasks ended last could decide 0.4% of the
  density's last digits (by at most 3e-8 of the largest density) and 1% of the gradient's; on many threads one run in some
  hundred. One command gives one set of bytes now. *Redo* nothing.
- **More grids of standard DTFE in one sweep** where partitions made them before: the values at the cell centres (`--field
  density velocity gradient ...`), `momentum_a`, `densityGradient_a`, scalars beside a velocity and their gradients, and the
  runs with `--poisson` and `--particle-fraction`. Other last digits, in units of a field's rms: the averages 1e-7 (rms) in
  even boxes; in a TNG box the momentum 4e-6 and the density's gradient 1e-5 (rms), 9e-3 and 0.03 in one cell, a halo's at
  the edge of the box (partitions round the positions of its images); the density and the velocity at the centres 1e-7 (rms).
  Of a gradient at the centres, which jumps from tetrahedron to tetrahedron, one cell in 100,000 to a million has the
  neighbouring tetrahedron's value: its centre lies on a face to seven digits. The new ones are nearer to a brute force in
  double precision. *Redo* nothing.
- **Standard DTFE with `--region` or `--region-mpc`** in a periodic box, and boxes of fewer than 10,000 particles or a few spacings thick,
  go in one sweep: other last digits (small boxes 1e-7 of a field's rms, 1e-5 in one cell of a gradient; a region of a TNG box 4e-8
  and 2e-5, but across the box's edge 5e-4 of the rms for the density's gradient and 0.1 of it in one cell, where the partitions
  rounded the positions of the images). A region's cells are the whole box's now, to 1e-7. *Redo* only regions that reach a whole box
  length, or nearly so, beyond the box: up to a quarter of their cells, at that end, had wrong densities (some half of the true one).
- **`--ngp`, `--cic`, `--tsc` and `--pcs`** go through the particles in one loop, without partitions, and sum in double precision:
  standard DTFE's density changes by up to 1e-4 of itself in the densest cells and the velocity by 1e-6 of the rms, the last digits
  that sums in single precision lost. The bytes are the same on any number of threads, and the grid holds all of the mass to 1e-8 (it
  lacked 1e-6). They make scalars now, also with `--scalars-extensive`. *Redo* every grid that PS-DTFE made with one of the four:
  those lacked particles near the box's faces (1 to 4% of the mass), or, made in partitions (which a larger run chose by itself) or
  with the particle store, held the particles that two partitions share twice: 1.4 to 2.5 times the mass in one test, more in smaller
  boxes. Nothing of standard DTFE's. PS-DTFE takes neither `--partition` nor `--resume` with them any more.
- **PS-DTFE's `--point-values` and its other values at the cell centres** never lie beyond the values at the corners of the tetrahedron:
  a centre on the face of a sliver took what the slope gives far outside it. Only tetrahedra a millionth of a cell thick can
  do so: none does on a 128³ grid of a TNG box of as many particles. *Redo* nothing.
- **PS-DTFE with `--grid-window`** goes in one sweep as the whole box does, more than twice as fast: other last digits (the
  density by 4e-8 of itself (rms) and 4e-6 (one cell), the velocity by at most 3e-6 of the rms, its gradient by 2e-5 (rms) and
  2e-4 (one cell)). Its `.tetTouch` is written only with `--ps-diagnostics`. In windows on grids of 65,536 cells a side and more
  the density came in steps (2e-4 of the mean there, half of it at a million cells); it no longer does. *Redo* only such windows.
- **PS-DTFE's fields without `_a`** (`density`, `velocity`, `gradient`, `divergence`, `shear`, `vorticity`, `scalar`,
  `scalarGradient`) are the values at the cell centres, as standard DTFE's are and as `--point-values` made them. They were
  the averages over the cells beside Exact averages, and one sample a cell of the deposit without these: on a 128³ grid of a
  42 Mpc box at z = 0 with as many particles half of the cells change by more than 18% from the averages, 43% from the
  samples. *Redo* those that go into one figure or table with new ones. Runs that do not go in one sweep of the box
  ([running.md](docs/running.md#values-at-the-cell-centres)) and the plain `dispersion` still give the old kind.
- **PS-DTFE's dispersion in a `--grid-window` that was asked for together with a gradient**: in a collapsed halo, with
  tetrahedra far smaller than a cell, single cells were off: by 2% of the window's rms in a box of crossed waves, by many
  times that rms where the halo was a thousandth of a cell wide. Now they are right to 1e-4. Without a gradient, and in grids
  of the whole box, it was right. *Redo* such windows of haloes (`dispersion_a` with `gradient_a`, `divergence_a`, `shear_a`
  or `vorticity_a`).
- **PS-DTFE's dispersion, momentum, density gradient, density-weighted velocity and scalars** go in one sweep of the box:
  other last digits (3e-5 of the rms, 5e-4 in one cell of a halo). *Redo* nothing but the dispersion of voids in windows on very fine
  grids: in the calm cells of a 42 Mpc box (0.1 to 2 km/s) σ² was off by 0.005% of itself (median) on 1024³ cells, 0.05% on 2048³ and
  5% on 4096³ (44% in one cell), and beside a gradient by 0.5%, 2% and 6%. Now it is right to 1e-5 of itself.
- **`lamina stack`'s velocity, dispersion and divergence** come from one sweep of the box, as its density did: other last digits
  than the window runs' (in units of a field's rms: 2e-7, 4e-6 and 8e-7 (rms)). *Redo* nothing.
- **PS-DTFE's `--ps-cell-streams`** goes in one sweep of the box, too: the same streams, but for some that cover less than a
  millionth of their cell (14 cells in a million of a 42 Mpc box at z = 0 have one more or less). The streams' velocities, of thin
  pieces right to 1e-3 of the rms, are right to single precision now. *Redo* nothing.
- **The density's gradient and the density-weighted velocity's derivatives of PS-DTFE** on very fine grids: other last
  digits, from sums with 16 more bits (1e-5 of the rms on 2048³ cells). *Redo* nothing.
- **PS-DTFE in boxes with uneven initial positions** (holes of more than 3.4 particle spacings, zoom simulations, particles that
  share a start, neighbours that moved half a box apart, starts far outside the box, masses near 1e-30) and on a grid of one cell
  goes in one sweep now. In partitions a tetrahedron as long as half the box was folded back to its nearest image; it now lies
  where its particles are, as a brute force has it, and particles with one start are one vertex, where one of them alone counted
  before. *Redo* grids of such boxes; no box of an evenly started simulation is touched. A box whose initial positions all have the
  same x, y or z ends with a line that says so, where it crashed. In zoom simulations with more than a
  million particles in one partition, four times the mean one, the last digits change, because that partition is cut on: *redo* nothing there.
- **The point server of PS-DTFE** (Explore's values at a point, `dtfelib.Estimator`, `--serve`) splits a periodic box of any size now,
  from 250,000 particles on before: the values in smaller boxes change in their fourteenth digit. *Redo* nothing. `--tessellation-cache` keeps
  compact copies (`.flat`) in place of CGAL's tessellation (`.tess`), which a folder that has it goes on using.
- **Standard DTFE on a very coarse grid** with most of millions of particles spread evenly in one cell: that cell's density wrapped
  round (2.5 instead of 34.5 for half of two million particles in one cell of 4³). *Redo* such grids; no simulation's are.
- **Text output** (`--output-format 111` to `114`): 9 digits (17 from the `-double` programs), which read back exactly, no longer
  6. In the 2D programs a scalar field on a redshift cone (`114`) has x and y before each value, as the vector fields had, no
  longer r and θ. *Redo* 2D cones whose first two columns are read.
- **`lamina stack` without `--method`** makes the exact averages over the pixels' cells; it took the values at the pixel
  centres. A stack that was begun goes on with its own method. *Redo* nothing; `--method point` still makes the other kind.
- **`lamina dmo` without `--code`** runs the particle-mesh code; it took Gadget-4. Its halos are softer: the power at the
  smallest scales is 23 to 63% lower ([docs/tng.md](docs/tng.md#fast-dmo-runs---code-pm)). A folder that holds a DMO run goes on with
  that run's code. *Redo* nothing; `--code gadget4` or `tree` resolves the halos.
- **The app's preset Quick look** makes exact averages; it took Sampled with one point a cell. On a mock box of 128³ particles
  and cells the sampled density is off by 20% of its rms and the velocity by 21%, in 1.7 times the processor time. Sampled is
  still a choice of *Quality*, and a job, preset or queue entry saved with it keeps it. *Redo* the quick looks that a number was
  read from.

## de155a2 (25 December 2026)

- **Linear theory** (`v_linear`, `slope_theory`, the means of `lamina box-set`): f = dlnD/dlna is exact, no longer a power of
  Ω_m. At most 0.5% at z ≥ 0, 5.8% at a = 2, 25% at a = 5. *Redo* the tables that go into one figure together.
- **DMO runs with other dark energy made by `lamina runs grids`**: the theory curves and Explore's path lines took
  Planck 2015's Λ (dt/da at a = 2 off by 1.2 for w0 = −0.8, by 4.3 without dark energy). *Redo* those tables; `lamina
  profiles --restack` keeps the old table's cosmology.
- **`velocity_linear` grids**, and the potential and acceleration of runs whose Ω_m or h is not Planck 2015's.
  `lamina meanfield --extra velocity_linear` makes the first again by itself; the other two need `--force`.
- **The figure of void statistics against smoothing** (`plot_smoothing_comparison.py`) on grids that are not 512³: its 10-cell
  point was measured at 10 cells of a 512³ grid and drawn at 10 of the grid at hand (half the smoothing on 1024³). *Redo* those.
- **`PS-DTFE --ps-cell-streams`, stopped and resumed**: the records of the partitions before the stop were missing. *Redo* such
  runs.
- **Thick slices of the density-weighted velocity** are averaged by mass, no longer by volume.
- **`lamina slices`** writes `streams_multi` (a mean count of 2 and more) and `streams_touched` (above 1) in place of
  `streams_multi_percent`.
- **`lamina phase-halos` on R200c**: the published splashback curves lay about 40% too low at z = 0; the halos' own R200m/R200c
  lifts them now. With M200m nothing changes.
- **Error bars** of shares that are 0 or 1, and of the halo mass function in voids over the box's.
- **`--ps-vertex-mass` in a box that is not periodic**: the density was too large by a constant factor. *Redo* such runs.
- **`--ps-elements`** on lattices half a spacing off the box edge with sites taken from the initial positions: the curved cells
  are always cut one way. *Redo* pairs of such runs that are compared.
- **`DTFE --voronoi` and `--sph`** gave other quantities than they said. *Redo* such runs. Particles at exactly one place keep
  their mass on every route of standard DTFE.

## 467f79a (24 December 2026)

- **`--serve --ps-flat-tets`**: small requests missed streams of the tetrahedra that this option thickens. *Redo* those.
- **`--sample-points`** gave a point with an infinite coordinate a stream count; it is refused now.

## 8dec900 and c3c60c8 (23 and 24 December 2026)

- **Smoothing in Explore**: 2e-7 of the map's highest value, then 1e-6 of each cell (1e-5 for widths of 3.3 to 3.7 cells). Empty
  cells were up to 7e-4 of their value off before. *Redo* nothing.

## b52dbc3 (23 December 2026)

- **`--ps-elements`**: the same grids to 1e-6; a tetrahedron pressed flat, which could lose or add mass, is deposited where it
  lies. *Redo* a run whose log did not give the total mass back.

## a26c6b5 (23 December 2026)

- **The void figures on grids that are not 512³**: every script finds the voids with lamina's own window (about 1.1 smoothing
  lengths), not with as many cells as on a 512³ grid. *Redo* those figures.

## cba2323 (22 December 2026)

- **Voids of any size are kept** (`--gate none` is the default of every void command). Before, one with a semi-axis over 10
  smoothing lengths or half the box was left out, as `--gate ellipsoid` still does. *Redo* void tables that are compared with
  newer ones.

## aa1f73c (17 December 2026)

- **PS-DTFE keeps the particles' positions in double** also in the single-precision program. Before, 0.24% of the cells of a
  TNG100-3 map were off by more than 1e-3 and 0.003% by more than 10%, in streaks in the caustics; now they agree with
  `PS-DTFE-double` to the last digits. *Redo* maps of caustics seen from close by; means and profiles do not notice. Its
  tessellation caches of before are built again.

## 3d90216 (15 December 2026)

- **Voids come from `lamina voids`, with rules of its own.** Semi-axes √(|δ|/λ) in place of 2/√λ, so √|δ|/2 times the old sizes
  (0.42 at δ = −0.7); no minima above the mean density; the ridge is the first maximum beyond R_v, not the highest anywhere; the
  Hessian in double. *Redo* every void table from before; `lamina voids --python` still gives the old lists.

## 61ed6d3 and 249053a (14 December 2026)

- **`PS-DTFE-double`**: the density no longer depends in its last digits on the other fields that are asked for. *Redo* nothing.
- **Face gradients on the graphics card** in the last digits of single precision. *Redo* nothing.
