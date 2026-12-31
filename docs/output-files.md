# Output files

Each field goes to `<output root>.<suffix>`: the cell average under `a_<suffix>` (`.a_den`), under the plain suffix
(`.den`) the value at the cell centre (in a PS-DTFE run that does not go in one sweep of the box, [one near the
average](running.md#values-at-the-cell-centres)). A grid file is raw float32 (float64 from the `-double` programs),
N^3 cells in C order, a vector field's components side by side in each cell, with no header (`--output-format` selects
text, whose numbers have the digits that read back exactly, or a binary format with a header instead). The density is
rho/rho_bar. In a `--grid-window` run the text format with the grid index counts from the window's first cell, and the
one with the position goes on past the box edge where the window does; that of a redshift cone gives the cell's x and
y (and z).

| `--field` | file | components |
|---|---|---|
| `density`, `density_a` | `.den`, `.a_den` | 1 |
| `velocity` | `.vel` | 3 |
| `gradient`, `divergence`, `shear`, `vorticity` | `.velGrad`, `.velDiv`, `.velShear`, `.velVort` | 9, 1, 5, 3 |
| `dispersion` (PS-DTFE) | `.velDisp` + `.velDispTensor` | trace + 6 (xx xy xz yy yz zz) |
| `scalar`, `scalarGradient` | `.scalar`, `.scalarGrad` | the scalar and its gradient |

```python
import numpy as np
vel = np.fromfile("out.a_vel", dtype=np.float32).reshape(N, N, N, 3)
```

`dtfelib` finds the files and the units of an output by itself:

```python
from dtfelib import FieldSet

fs = FieldSet("/path/to/data/TNG100/TNG100-3-Dark/snapdir_099")   # the estimator found from the files
rho = fs.density(units="mean")                  # rho/rho_bar for both estimators
v = fs.load("velocity")                         # (N, N, N, 3) in km/s
div = fs.load("divergence", mean_field=True)    # the divergence of the mean velocity for both estimators
```

`./lamina field-table` lists every grid file an output can hold, from the one table the programs, the analysis and
Python read (`src/field_table.h`; `--json` prints `python/dtfelib/field_table.json`): its components in 3D and 2D,
units, which run writes it, and how its coarse copy is made. A run's own list comes from `--list-outputs`
([running.md](running.md#memory-and-long-runs)).

Grids of a part of a box (`--grid-window`, `--region`, `--partition-index`) or of a box given with `--box` have
`<output root>.extent.json` beside them: that box in Mpc, the window, and whether the grids are the whole periodic box.
The `lamina` tools place a region's grids by it and refuse a window's (`lamina voids` takes one with `--region`, the
window in Mpc); those that need the whole periodic box refuse both. A later run of the whole box under the same name
deletes it.

## PS-DTFE's extra files

| File | Holds |
| --- | --- |
| `.streams`, `.a_streams` | The stream count |
| `.hidden_streams` | A bitmask of streams the count misses |
| `.tetTouch` | With `--ps-diagnostics` and the exact deposit: how many tetrahedra touch each cell |
| `.a_velDivStreams`, ... | With the face gradient and `--ps-stream-twins`: the [stream average's](#mean-field-grids) derivatives |
| `.a_massFluxDiv` | With the face gradient: the mass flux divergence |
| `.a_velRho`, `.a_velDivRho`, `.a_velShearRho`, `.a_velVortRho` | With `--field velocityRho_a` ... on the CPU: the [density-weighted](#mean-field-grids) velocity and its divergence, shear and vorticity (3, 1, 5, 3 components) |
| `.caustic`, `.causticClass` | With `--ps-caustics`: the caustics |
| `.a_stream_n`, `.a_stream_rec` | With `--ps-cell-streams K`: each cell's stream count (uint32) and its streams' records (float32 x 5: ρ_s/ρ̄, volume fraction, vx vy vz; at most K a cell) |
| `.a_cellStreams`, `.a_cellStreamsMajor`, `.a_stream1Den`, `.a_stream2Den`, `.a_stream1Share` | With `--ps-cell-streams`: the [per-stream maps](running.md#per-stream-maps) Explore shows |
| `.a_annihilation`, `.a_annihilationSame` | With `--ps-annihilation`, in place of the fields: the mean of the density squared in each cell, <rho^2>/rho_bar^2, and the part of it within single streams (docs/running.md#the-annihilation-signal) |
| `.a_foldClass` | From `./lamina fold-class`: 0 void, 1 wall, 2 filament, 3 halo, by the axes along which the matter has crossed other matter (docs/running.md#void-wall-filament-or-halo-from-the-folds) |
| `.a_nexusClass` | From `./lamina nexus`, for either program's density: 0 void, 1 wall, 2 filament, 3 node, by the density's shape over several smoothing lengths (docs/running.md#node-filament-wall-or-void-from-the-density-nexus) |
| `.a_tngPhi`, `.a_tngVelDisp`, `.a_gasDen`, `.a_gasTemp`, `.a_gasMetal`, `.a_gasB` | From `./lamina tng-fields`: TNG's own potential, velocity dispersion and gas (docs/tng.md#tngs-own-fields) |

How much of the volume is multi-stream: an averaged count (`.a_streams`) is the cell's volume-weighted mean, 1 + 2f
where a fold of three streams fills a share f of the cell. Count the cells with 2 or more: at least about half of such a
cell lies in a fold, and the share moves little with the cell size while the cells are small. The cells above 1 are those a fold reaches at all,
which is a statement about the grid as much as about the sheet. On a 64^3-particle box at z = 0, with cells of 1, 1/2
and 1/4 particle spacing, 41%, 28% and 20% of the cells were above 1 but 10.8%, 10.6% and 10.6% at 2 or more. At
z = 2, where the folds are thinner than a cell, that share still grew from 2.0% to 2.5%, and cells of 2, 4 and 8 particle
spacings of a 128^3 box at z = 0 gave 13.3%, 14.8% and 17.7% where the volume itself is 11.8%. The mean of the count over the
box does not depend on the cells at all (1.084 there with all three). `./lamina multistream <output>` counts the volume at
points instead, whatever the cells, and can take the same detail in boxes of different particle numbers: use it to compare
boxes, grids or redshifts ([running.md](running.md#the-multi-stream-volume)).
`./lamina convergence <output> --pair <other output>` writes both shares for the box and inside each void, for two
PS-DTFE outputs of one snapshot (such as Delaunay against curved cells), beside the matched voids' sizes and shapes, and
`./lamina slices <output> --fields streams` for the box and its middle slices (`streams_multi`, 2 or more, and
`streams_touched`, above 1).

`--ps-no-stream-average` and `--ps-no-mass-flux` leave the face gradient's extra grids out and lower the run's
memory peak (in a periodic box the mean-flow grids stay the same to the byte). `--ps-no-diagnostics` leaves out
`.hidden_streams` and `.caustic` (4 B per cell less at the peak; the slice stacks' runs pass it); every other file stays
the same to the byte. `--ps-diagnostics` adds `.tetTouch` (4 B per cell at the peak and on disk): it is counted cell by cell,
so such a run takes neither the sweep nor the deposit by shared faces and is several times slower. It is ignored, with a warning,
with `--ps-no-diagnostics` or `--sampled`.

## Mean-field grids

Where streams overlap, a velocity derivative can mean three things:

- **∇⟨v⟩**, the derivative of the mean velocity: what the maps and the analysis use. An Exact PS-DTFE run and standard DTFE
  write it themselves (`.a_velDiv`, `.a_velShear`, `.a_velVort`, `.a_velGrad`). For a PS-DTFE run without the face
  gradient, `./lamina meanfield` makes it from the velocity grid (`.a_velDivMean`, `.a_velShearMean`, `.a_velVortMean`,
  `.a_velGradMean`).
- **⟨∇v⟩**, the mean of the streams' own derivatives: `.a_velDivStreams`, ... (`PS_STREAM_TWINS`; *Stream-averaged
  derivatives* on the Grids tab). In a run without the face gradient, `.a_velDiv`, ... are these.
- The derivative of the **density-weighted velocity** Σρ_s v_s / Σρ_s, the cell's momentum over its mass (Hahn, Angulo &
  Abel 2015): `.a_velDivRho`, ... (`PS_DENSITY_WEIGHTED`; *Density-weighted* on the Grids tab). The mean velocity weighs the
  streams at a point equally. The two agree where there is one stream; where streams overlap, the density-weighted one has
  vorticity although each stream has none.

The drivers run `./lamina meanfield` after a run; for an older output use *Make missing files…* on the Runs tab, or the
command itself. It also writes these optional fields, of standard DTFE too, when they are asked for (*Extra mean-field
grids* on the Grids tab, `MEAN_FIELD_EXTRA`, or `--extra`; `--no-defaults` leaves the derivatives out):

| Name | File | Holds | Components |
| --- | --- | --- | --- |
| `potential` | `.a_phi` | φ in (km/s)², from ∇²φ = 3/2 Ω_m H₀² δ / a | 1 |
| `acceleration` | `.a_accel` | −∇φ | 3 |
| `tidal` | `.a_tidal` | the tidal tensor ∂ᵢ∂ⱼ∇⁻²δ, whose trace is δ | 6 |
| `velocity_linear` | `.a_velLin` | the velocity of linear theory, −aHf∇∇⁻²δ with f = dlnD/dlna, in km/s | 3 |
| `density_gradient` | `.a_denGrad` | ∇δ in 1/Mpc | 3 |
| `momentum` | `.a_momentum` | ρ/ρ̄ v | 3 |
| `qcriterion` | `.a_velQ` | (\|Ω\|² − \|S\|²)/2 of the velocity gradient | 1 |
| `helicity` | `.a_velHelicity` | v·(∇×v) | 1 |
| `helmholtz` | `.a_velCurlFree`, `.a_velRot` | the curl-free and the rotational part of the velocity | 3, 3 |

```bash
./lamina meanfield --extra "potential helmholtz tidal" /path/to/data/TNG100/TNG100-3-Dark/snapdir_099/ps_output1024
```

Each field is its own grid in the run's precision. The Q-criterion and the helicity come from the run's own `.a_velGrad`
where that is the gradient of the mean velocity, else from the velocity's spectral derivative. A run whose Exact deposit
is on the CPU writes the momentum and the density gradient itself, as exact cell averages
(`--field momentum_a densityGradient_a`; PS-DTFE's density gradient needs the face gradient). The potential, the
acceleration and the linear velocity are made again when the command is run and the snapshot's cosmology is no longer the
one they were made with.

## Copies for Explore

- `./lamina coarse <output root>` writes every grid at 512³ and 256³ in `coarse512/` and `coarse256/`: the mean over
  blocks of cells, for bitmasks every flag set in them, for the velocity dispersion the dispersion of the whole block.
  Explore shows them while it reads the full grid.
- `./lamina bricks <output root>` writes fast-read copies in `bricks/` (the density and the velocity; `--all` every grid):
  the same bytes as bricks of 32³ cells, so that a plane across any axis is a few short reads. It takes as much disk as
  the grids it copies; `--keep-free-gb` leaves room.

DTFE and PS-DTFE make the same files while they make the grids, from the planes in memory: `--coarse-copies 512 256` and
`--fast-read-copies main` (the density and the velocity) or `all`. No grid is read again for them. They take their memory
from the run's budget; with little of it, planes are read back at the end. `--keep-free-gb` leaves the fast-read copies out
where they would leave less of the disk free. If the disk fills up while the run writes, the copies are deleted and the
grids get their room. Only whole 3D grids with as many cells along each axis have copies.

The drivers ask for them for a run of 512³ or more, and make what is missing after it.
A copy counts only while its grid is unchanged.

## The manifest

Each output keeps one record of how its parts were made, `<output root>.manifest.json`, with a section per part:

- `run`: written by the drivers after a run that finished and wrote every file its plan names (`--list-outputs`):
  the program and its size and time, the run's arguments, how it made the velocity gradient (`face`, `per-tet` or `none`),
  the size and time of each file it read (the snapshot, the initial positions, a points file) and of each file it
  wrote. A later step can see from it whether the run's grids
  are still the ones that run wrote (`./lamina manifest check-run -- <command>`), and the drivers do not run a
  snapshot again while it holds for the command they would run ([tng.md](tng.md#run-logs)).
- `meanfield`: the mean-field grids and the velocity (and density) grid they were made from.
- `tng_fields`: per field of [TNG's own](tng.md#tngs-own-fields), its grid, the files its columns came from and the gas's samples.
- `coarse`: per level, the coarse copies and the full grids they were made from.
- `bricks`: the fast-read copies and the grids they copy (size and time of each).

The fast-read copy of a grid, `bricks/<prefix>.<suffix>`, holds the bricks in C order (x slowest), each brick's cells in
C order, a cell's values together, the last brick along an axis padded with zero cells where 32 does not divide the
grid. Brick (bx, by, bz) starts at ((bx·nb + by)·nb + bz)·32³ cells, nb = ⌈n/32⌉ bricks a side, so a plane across any
axis is nb² reads of one brick each. The `bricks/` folder can be deleted.

A step that finds its section no longer matching the files makes its part again and rewrites only that section; the
file is written whole under a folder lock, so steps running side by side keep each other's sections.
`./lamina manifest <output root>` prints it. A run that made the copies itself leaves the record of each folder beside them,
`coarse<L>/<prefix>.coarse.json` and `bricks/<prefix>.bricks.json`. It counts over the manifest's, and `lamina coarse` and
`lamina bricks` move it there. Older outputs have `<output root>.meanfield.json` and the coarse copies' file: these are
still read, and removed when the step writes its section.

## The void catalogue

After a run that wrote the density, the drivers run `./lamina voids <output root>` (`VOIDS=0`: not). It writes
`<output root>.voids_gatenone.h5` (`_avg<k>` in the name when the grid was averaged in k^3-cell blocks to fit in
memory): the minima of the density contrast smoothed at 10 cells of a 512^3 grid of the box, under `voids/` (cell
`coords`, `positions_mpc`, Hessian `eigenvalues` (from double-precision transforms; `--python`: float32, as Python),
`semi_axes` and `r_eff_mpc` at half the depth, `r_v_cells` where the shell-mean contrast first rises through 0,
`r_v_delta08_cells` where the enclosed contrast rises through -0.8 (`raw08_r_cells` on the raw density, from every cell of
the sphere, each by the part of it inside),
`well_resolved`, `distinct`), and under `extrema/` the other fields' own: the velocity divergence's and the potential's
maxima and the single-stream regions. The settings it was built with are attributes of the file; a run that changes the
grids makes `./lamina voids` build it again, and `--python` writes the Python pipeline's catalogue.
`--smoothing fourier` applies the same truncated Gaussian kernel in Fourier space (periodic boxes; the double-precision
result rounded once, where the default float32 passes round at every pass; `_fourier` in the name, `smoothing` among the
attributes); the default, `real`, is the Python pipeline's. `well_resolved` marks the underdense minima whose curvature
semi-axes, 2/√|eigenvalue|, are at least a cell long and within a factor of 10 of one another, whatever the void's size.
`--gate ellipsoid` also leaves out those with a semi-axis over 10 smoothing lengths or half the box, which are the
largest voids (TNG300-3 at z = 0, 5.9 Mpc: 400 distinct voids, 573 without that limit). Its file is
`<output root>.voids.h5`, and neither gate's file is read for the other. Explore draws both smoothings, and the figure
scripts take their voids from it, through the `lamina` tables. In Python, `dtfelib.lamina.read_catalogue(file)` gives its
columns by name.

`--sparse` is for a grid of halos, galaxies or other sparse samples (`_sparse` in the name). Two rules change; without it the
list is as it was.

- `distinct`: from the deepest void on, a void with its centre in the sphere of a deeper one that is kept is not distinct. That
  sphere has the smaller of `r_v_cells` and the fitted ellipsoid's radius. Few tracers leave regions that are almost empty and flat
  at the bottom, where the ellipsoid can reach over 10 smoothing lengths and take dozens of other voids. With `--sparse` the sphere
  reaches at most to where the void's shell-mean contrast has risen to half the depth (`r_half_cells`). Either way a void without
  an R_v, whose shell mean stays below the mean density as far as it is measured, has its sphere but is not distinct itself.
- The minima: each is the least of a box of a whole, odd number of cells, about 1.1 smoothing lengths wide. That box steps with the
  cell size: at 3.63 cells of smoothing (a box of 3) there are 7% more minima of dark matter and 11% more of halos than at 3.64 (a
  box of 5). With `--sparse` it is the least within half a smoothing length each way, at least a cell, with the field linear between
  the cells: from 2 cells of smoothing on the number no longer depends on the cells, and at 10 cells it is the box of 11. The
  other fields' extrema keep the box.

`--sparse` keeps voids apart that a wall separates: in samples of halos the default takes 1 in 6 of the voids it leaves out across a
wall of over 20% of their depth, `--sparse` hardly any. The price is more pairs with almost no wall between them (21% of the
distinct voids against 15%). In dark matter most of the voids it adds are such pairs. When `./lamina voids` builds a list without it and
at least 5 voids, and 5% of the number of distinct ones, lie past the half-depth radius of the void that takes them, it says so.
The tables made from such a list have `rules` = `sparse`; the list itself has the attributes `window_rule` (`sigma`) and
`distinct_rule` (`measured`). `--footprint` and `--python` do not go with it, and `lamina fields`, `fieldstats`, `fate` and `track`, which go
by the simulation's own density and particles, do not take it.

A file with `_light` at the end of its name has the voids without the raw-density radii (`raw08...` are NaN) and without
the `extrema/`: `lamina convergence` builds it for the block-averaged grids and `lamina shapes --light-catalogue`
(`plot_smoothing_comparison.py`) for another smoothing, where no full catalogue is there yet. The attributes say what a
file has (`extrema_searched`: 1 when the other fields' extrema were looked for), and one without them is never read for a
full one: `./lamina voids` builds that beside it.

`plot_void_profile_evolution.py` keeps each snapshot's measured profiles (`per_snapshot/profiles_<snap>.h5` in its figure
folder), and a later run measures a snapshot again only where the table does not hold any more (`lamina profiles
--reuse`): its attribute `made_from` has the size and date of every grid file read and of the program, the box, the redshift
and cosmology, and the settings, `catalogue_stamp` those of the void catalogue, and all of it must be as it is now.
`--measure` measures all of them again, `--replot` draws from the tables without a look at the grids.

`./lamina profiles <output> -o <table> --fields gas_temperature,dispersion` (`plot_void_profiles.py --fields` for the figures)
measures other grids of the output around the same voids, on the same points as the density; the numbers of the density, the
velocity and the streams stay as they are. `profile_<field>` and `profile_<field>_median` are each shell's mean and median, one row
a void. Per bin of radius `<field>_mean` is the mean over the voids of the means and `<field>_median` the median over the voids of
the medians, both with the 16% and 84% of the bootstrap (`_lo`, `_hi`), in the units of the attribute `<field>_unit`: the
dispersion in (km/s)², times the scale factor from the file's units. The median is for fields that span decades, where a few
hot or dense points carry the mean. It is the same on a logarithmic scale, and a void whose shell is 0 counts in it as any
other: no logarithm is taken, so none is left out. `<field>_box` is the mean of the whole grid, and `fields` names the grids that
were there; one the output lacks is left out with a line that says so.

Where the grids' folder is not writable, and for every catalogue the app builds (Explore's outlines, the Runs tab's
*Make missing files…*), the file goes in lamina's cache instead
(`$LAMINA_CACHE_DIR/voids`, else `~/Library/Caches/lamina/voids` on macOS, `~/.cache/lamina/voids` on Linux), named
by the output and a hash of its path. Both sides read both places, so a catalogue is built once: `./lamina voids`
reads a matching one in the cache before writing beside the grids, and the app reads one beside the grids.

The field figure scripts (`plot_PDF_CDF`, `plot_eigenvalues`, `plot_ellipses_contour_3D`,
`plot_tidal_correlation`) read `<output root>.fields.h5` (`_s<sigma>Mpc` in the name at another smoothing), which
`./lamina fields` writes next to the grids (`analyze.py compute` builds it): the smoothed contrast's critical points
(`minima`, `maxima`, `saddle1`, `saddle2`: cell `_coords`, `_values`, Hessian `_eigenvalues`; the contrast's mean and
spread as attributes), the Hessian's eigenvalues on the three middle slices (`eig<d>_lambda1..3`, `_trace`, `_det`),
the contrast and the potential there (`delta_slice<d>`, `phi_slice<d>`), the potential's maxima and, with `--tidal`,
the tidal tensor's eigenvalues and eigenvectors at the catalogue's voids. It is built again when the grid, the
smoothing or the catalogue changes.

A grid that does not fit in memory is measured in the void catalogue's own way by `./lamina fields`, `phi-voids` and
`convergence`: averaged over blocks of 2³, 4³ or 8³ cells first, as long as the smoothing is at least 4 of them, with the voids
in the same blocks (`_avg2` in the file names; `n_grid`, `cell_mpc` and every `_coords` are the averaged grid's). The plan is
the catalogue's, 29 bytes a cell in 60% of the RAM (`--memory-gb`) less 3.7 GB: grids up to about 340³ on 8 GB, 600³ on 16,
830³ on 32 and 1080³ on 64 keep their own cells, and `--coarsen 1` keeps them at any size. Where the blocks would be too coarse
for the smoothing, the grid itself is measured if the free memory has room for it.

The numbers of `./lamina fieldstats` (how many critical points there are depends on the cells), `spectrum`, `veldiv`, `compare`
and `phase-halos` are the grid's own. A grid that does not fit in the free memory is refused, with the memory needed and there
is; `./lamina fieldstats --coarsen 2` takes the averages all the same.

`plot_phi_delta` draws a table `./lamina phi-voids` writes to a temporary folder for each snapshot (random bands
seeded per snapshot, so nothing is kept): the match of the potential's maxima to the voids (a maximum within one
R_v of a void centre is in that void; `--match-cells` the old fixed cell distance), the contrast at the maxima, the
stacked shell profile around them, and the planes through the maxima it draws.
`plot_velDiv_den` draws a table `./lamina veldiv` writes to a temporary folder for each snapshot: the slopes of the
divergence against the contrast, the linear regime's Pearson coefficient and residual spread, linear theory's slope,
the scatter sample (seeded per snapshot) and the middle planes of the contrast, the divergence and the residual.
The linear theory in the `lamina` tables (veldiv, spectrum, profiles, environment, population) and in Explore (flow
lines, caustic skeleton, the cluster and void presets) takes Omega_m, Omega_Lambda, Omega_b, h and the dark energy's w0
and wa from the merged snapshot beside the grids, else the snapshot they were made from: `Omega0`, `OmegaLambda`,
`OmegaBaryon`, `HubbleParam`, `DarkEnergyW0`, `DarkEnergyWa` in its header, Gadget-4's in `/Parameters`, SWIFT's in
`/Cosmology`. What the snapshot lacks comes from the run's `dmo.json` or `zoom.json`, else it is Planck 2015's, with a
line in the terminal and a note in Explore. The table records them (`omega_m`, `omega_lambda`, `hubble_h`) and where
they came from (`cosmology` = header, dmo.json (twin.json for a run made before 2027), zoom.json, planck2015, or
header+ one of the last three; header: the snapshot itself).
`plot_pk_compare` draws `./lamina spectrum`: P(k) with the cell window divided out (`P`; `P_raw` as measured),
linear theory and Halofit (Takahashi et al. 2012), each also averaged over the modes of every bin.
`plot_shear_triaxial` draws `./lamina shear`: the three middle slices' maps and the statistics over every cell of
the cube, smoothed at the void catalogue's length in Mpc.

The figure scripts in `python/plot` only draw: every number in a figure, legend, summary `.txt` or `.npz` comes from
a `lamina` table, and the scripts read no grid, catalogue or header themselves (`tests/py_plot_imports_test.py`
checks their imports). The tables behind the other figures, each written to a temporary folder:
`./lamina fieldstats` (`plot_PDF_CDF`, `plot_eigenvalues`, `plot_tidal_correlation`, `plot_ellipses_contour_3D`:
the critical points' height pdf, fit and cdf, eigenvalue percentiles, tidal alignment, ellipse sections),
`./lamina shapes` (`plot_contour_filter`, `plot_shape_filter`, `plot_smoothing_comparison`: shape statistics,
KDEs, contour levels, Gaussian fits, the GRF theory curves), `./lamina slices` (`plot_DTFE`, `plot_PS_DTFE`: the
middle slices, arrows and their statistics), `./lamina skeleton` (`plot_caustic_skeleton`),
`./lamina basins`, `./lamina void-tree`, `./lamina convergence --pair`, `./lamina anti-halos`, `./lamina fold-class`,
`./lamina multistream`, `./lamina nexus` and `./lamina stream-velocities` (`plot_void_basins`, `plot_void_tree`,
`plot_void_pairs`, `plot_fold_class`, `plot_multistream`,
`plot_nexus`, `plot_stream_velocities`, `plot_anti_halos`: these keep their table beside the figures), `./lamina zoom --report` (`plot_zoom`: `cluster.json` in
the zoom's folder),
`./lamina pointmaps plane|stack` (`plot_pointeval*`: point-evaluated planes, a stack's slices and slab means), and
`./lamina redshifts` (a simulation's snapshot -> redshift table, each snapshot folder's own header redshift and the
box; `dtfelib.config` reads the box of a simulation it does not list and checks the ladder through it).

## The caustic skeleton's surfaces

`./lamina skeleton-mesh <output root> -o skeleton.hdf5` writes what the 3D view's *Caustic skeleton* shows: the walls and
filaments of the caustic skeleton (Feldbrugge et al. 2018), found in the initial conditions smoothed over `--smoothing`
Mpc and moved to the snapshot with its particles.

| Dataset | Holds |
| --- | --- |
| `Corners` | The walls' corners, x, y, z as fractions of the box |
| `Normals` | Their normals, times 127 |
| `Lambda1` | The largest eigenvalue there, on the snapshot's linear growth (1 where matter first folds) |
| `Triangles` | Three corners each; a triangle may cross the box's edge |
| `Swallowtail`, `Umbilic` | The filaments as segments: two points a row, as fractions of the box |

`MotionFollows` in the header is how well the matter has moved as the initial conditions say: near 1 for those of the
snapshot's own run; under 0.5 nothing is written.

The app keeps these files in `$LAMINA_CACHE_DIR/skeleton` (else `~/Library/Caches/lamina/skeleton`, on Linux
`~/.cache/lamina/skeleton`), a new one when the snapshot, the initial conditions or the smoothing change.

## Tables for Explore's presets

The presets of Explore and the 3D view read these besides the grids. The Grids tab makes them after the grids of each
snapshot (*More* > *For Explore's presets*, or the preset *Voids and folds*), the drivers with
[`EXPLORE_TABLES`](tng.md#knobs), and `./lamina explore tables <output root>...` for grids that are there.
Without them the app makes the void tables and the skeleton itself when a preset first asks for them.

| Word | On the tab | Holds |
| --- | --- | --- |
| `tree` | *Void tree* | [`lamina void-tree`](tng.md#voids-inside-voids-lamina-void-tree) at the void catalogue's smoothing (10 cells of a 512³ grid of the box), and at half of it with the voids' cells |
| `skeleton` | *Caustic skeleton* | the surfaces above, at about 3 Mpc √(box / 110 Mpc) |
| `fold_class` | *Fold class* | `.a_foldClass`, beside the grids; PS-DTFE only |
| `nexus_class` | *NEXUS+ class* | `.a_nexusClass`, beside the grids |
| `fates` | *Void fates* | [`lamina basins`](tng.md#which-voids-survive-lamina-basins) of the snapshot in all others of the run with the same output prefix, at about 3 Mpc √(box / 110 Mpc), once the last snapshot is done |

The class grids are as large as the density. The rest is in the cache folder, up to 20 GB in `tables` and 4 GB in
`skeleton`; the least recently used go first. A name holds a hash of the paths, sizes and dates of the files it was made
from: new grids and a run in another folder get new tables, and after one more snapshot so do the fates of the others.
`--plan` prints where each is and what is still to make.

A run leaves out what needs the whole periodic box in 3D where it has none, what is short of memory or disk, and the
fates of a single snapshot; it says so in the log. A table that fails does not stop the run. The fold class holds the
positions of all particles in memory. Every table of the fates goes through all snapshots, so N snapshots take N² passes.

## Box sets

`./lamina box-set <folder>` ([tng.md](tng.md#many-boxes-lamina-box-set)) writes:

| File | Holds |
| --- | --- |
| `set.json` | The set's settings, seeds and `--keep` |
| `box-<seed>/` | A dark-matter-only (DMO) run's folder (`dmo.json`, `output/`, and `ics/`, `snapdir_NNN/ps_output.*` with `--keep`), and `logs/` with every step's log |
| `box-<seed>/tables/zZ_sS_population.h5`, `..._profiles.h5`, `..._multistream.h5`, `..._voids.h5` | The box's void size functions, stacked profiles, multi-stream volume (`lamina multistream`'s) and catalogue at redshift Z, smoothed over S Mpc |
| `combined/zZ_sS.h5` | The set together, such as `z0.00_s5.91.h5` |
| `pairs/zZ_with_zY_sS.h5` | With `--pair`: what changes from the other set's output at redshift Y to this one's at Z |

In a combined table the size functions are means over the boxes and come with `<name>_err`, the error of that mean from
the scatter between the boxes, and `<name>_scatter`, the scatter of a single box. The profiles are means over all voids of
the set; their `<name>_err` comes from leaving out one box at a time (NaN where fewer than two boxes have a void):

| Dataset | Holds |
| --- | --- |
| `radii_mpc`, `n_cum`; `edges_mpc`, `dn_dlnr` | All distinct voids by their radius R_v: the number density above R, and per ln R in bins (Mpc^-3) |
| `sf_n_cum`, `sf_dn_dlnr`, `sf_theory_...` | The same by the radius within which the mean density is 0.2, as the linear-theory size function counts voids, and that theory (`sf_theory_r_mpc`; `..._binned` over the same bins) |
| `<name>_boxes`, `<name>_count`, `<name>_poisson` | Every box's own numbers, the voids counted in all boxes, and the Poisson error of the mean |
| `bins`, `density`, `v_r`, `v_r_linear`, `single` | The profiles stacked in `profile_edges` of R_v, against the distance in R_v: density, radial velocity, linear theory's velocity, single-stream share |
| `r_v`, `r_v_box`, `e`, `p`, `e_box`, `e_median`, `p_median` | The voids one by one with their box, and the shapes of the well-resolved ones |
| `seeds`, `voids_per_box`, `multi_stream_per_box`, `single_stream_per_box` | Per box; the multi-stream volume has three streams or more, the single-stream one counts the grid's cells without any fold |

A table of pairs compares the boxes of one seed. Its changes are fractions (0.04: 4% more than in the other set) of the
numbers of all boxes together, each with `..._err` from leaving out one pair at a time; a `_with` in a name is the other set:

| Dataset | Holds |
| --- | --- |
| `names`, `labels`; `change`, `change_err`, `change_scatter` | The numbers compared: the multi-stream volume (three streams or more) of the box and of the voids, the number of voids, their median radius R_v, central depth and axis ratio c/a, and the share of the grid's cells that a fold reaches, in the box and in the voids; the scatter is that of one pair |
| `boxes`, `boxes_with`, `change_boxes` | Every box's own numbers, a row for each name, and each pair's change |
| `dn_dlnr_change`, `n_cum_change` | The change in the number of voids per bin of `edges_mpc` and above `radii_mpc`; `..._count`, `..._count_with` the voids counted |
| `density`, `v_r`, `single`, each with `_with` and `_difference` | The stacked profiles as in a combined table, and one more row for all voids |
| `multi_stream`, `multi_stream_change` | The multi-stream volume around all voids at the distances `multi_stream_bins` (of the boxes with two such voids or more), and its change |

Attributes `model` and `model_with` name the universes, `match` says what the two outputs have in common (`growth` or
`redshift`), `growth` and `growth_with` are sigma_8 at the outputs.

## Point outputs

`--sample-points FILE` writes one record per point (`.pts_den`, `.pts_vel`, ...) instead of grids; see
[running.md](running.md#values-at-any-points).

The values at the cell centres are in the plain fields' grid files (`.den`, `.vel`, `.velGrad`, `.velDiv`, `.velShear`,
`.velVort`, `.scalar`, `.scalarGrad`, `.streams`); see [running.md](running.md#values-at-the-cell-centres).

## Writing and progress

Every output is written as `<file>.part.<pid>` and the set is renamed into place after the last file. If the output
folder is gone by then, the program waits `LAMINA_OUTPUT_WAIT` seconds, writes the set to `$TMPDIR/lamina-rescue/`,
prints the `mv` command that puts it in place and exits with status 3. A run in one sweep writes its grids while it computes: where
their folder takes no more (a full disk), what there is of them moves to the rescue folder, and the run goes on there. While a run goes it keeps
`<output root>.runlog.progress`, a small JSON file with the phase, the time left and the memory.
