# Output files

Each field goes to `<output root>.<suffix>`: the value at the cell centre under the plain suffix, the cell average
under `a_<suffix>` (`.den` and `.a_den`). A grid file is raw float32 (float64 from the `-double` programs), N^3 cells
in C order, a vector field's components side by side in each cell, with no header (`--output-format` selects text or
a binary format with a header instead). The density is rho/rho_bar.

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

`./lamina field-table` lists every grid file an output can hold, from the one table the programs, the analysis and
Python read (`src/field_table.h`; `--json` prints `python/dtfelib/field_table.json`): its components in 3D and 2D,
units, which run writes it, and how its coarse copy is made. A run's own list comes from `--list-outputs`
(docs/running.md).

## PS-DTFE's extra files

| File | Holds |
| --- | --- |
| `.streams`, `.a_streams` | The stream count |
| `.hidden_streams` | A bitmask of streams the count misses |
| `.tetTouch` | With the exact deposit, in a `--grid-window` run or with `--ps-tet-touch`: the tetrahedra touching each cell |
| `.a_velDivStreams`, ... | With the face gradient, only those PS_STREAM_TWINS names (none by default): the stream average's derivatives |
| `.a_massFluxDiv` | With the face gradient: the mass flux divergence |
| `.a_velRho`, `.a_velDivRho`, `.a_velShearRho`, `.a_velVortRho` | When asked for (`PS_DENSITY_WEIGHTED`, `--field velocityRho_a` ...; the exact CPU deposit): the density-weighted velocity Σρ_s v_s / Σρ_s and its divergence, shear and vorticity (3, 1, 5, 3 components) |
| `.caustic`, `.causticClass` | With `--ps-caustics`: the caustics |
| `.a_stream_n`, `.a_stream_rec` | With `--ps-cell-streams K`: each cell's stream count (uint32) and its streams' records (float32 x 5: ρ_s/ρ̄, volume fraction, vx vy vz; at most K a cell) |
| `.a_cellStreams`, `.a_cellStreamsMajor`, `.a_stream1Den`, `.a_stream2Den`, `.a_stream1Share` | With `--ps-cell-streams`: the per-stream maps Explore shows (docs/running.md#per-stream-maps) |

How much of the volume is multi-stream: an averaged count (`.a_streams`) is the cell's volume-weighted mean, 1 + 2f
where a fold of three streams fills a share f of the cell. Count the cells with 2 or more: at least about half of such a
cell lies in a fold, and the share hardly moves with the cell size. The cells above 1 are those a fold reaches at all,
which is a statement about the grid as much as about the sheet. On a 64^3-particle box at z = 0, with cells of 1, 1/2
and 1/4 particle spacing, 41%, 28% and 20% of the cells were above 1 but 10.8%, 10.6% and 10.6% at 2 or more. At
z = 2, where the folds are thinner than a cell, that share still grew from 2.0% to 2.5%. The mean of the count over the
box does not depend on the cells at all (1.084 there with all three), so use it to compare grids or redshifts.
`./lamina convergence <output> --pair <other output>` writes both shares for the box and inside each void, for two
PS-DTFE outputs of one snapshot (such as Delaunay against curved cells), beside the matched voids' sizes and shapes.

`--ps-no-stream-average` and `--ps-no-mass-flux` leave the face gradient's extra grids out and lower the run's
memory peak (in a periodic box the mean-flow grids stay the same to the byte). `--ps-no-diagnostics` leaves out
`.hidden_streams`, `.tetTouch` and `.caustic` (4 B per cell less at the peak, 8 B in a window run, which writes
`.tetTouch` too; the slice stacks' runs pass it); every other file stays the same to the byte. A whole-box run writes
`.tetTouch` only with `--ps-tet-touch` (4 B per cell at the peak, 4.3 GB on disk per 1024³ output; ignored, with a
warning, with `--ps-no-diagnostics` or `--sampled`).

## Mean-field grids

After each run the drivers run `./lamina meanfield <output root>` (docs/launcher.md, *Mean-field grids*): each field
its own grid in the run's precision beside the velocity, vouched for by the output's manifest (below). The
velocity gradient's fields (a default the run left out, the Q-criterion, the helicity) are made from the run's own
`.a_velGrad` where it holds the mean flow's (standard DTFE, the face gradient: exact cell averages), else from the
velocity's spectral derivative.

| File | Holds | Components |
| --- | --- | --- |
| `.a_velDivMean`, `.a_velShearMean`, `.a_velVortMean`, `.a_velGradMean` | PS-DTFE without the face gradient: the mean field's divergence, shear, vorticity, gradient (`MEAN_FIELD_GRIDS`) | 1, 5, 3, 9 |
| `.a_phi`, `.a_tidal`, `.a_accel`, `.a_velLin`, `.a_denGrad`, `.a_momentum` | When asked for (`MEAN_FIELD_EXTRA`): the potential, tidal tensor, acceleration, linear-theory velocity, density gradient, momentum (the last two written by the run itself, exact, where its exact deposit runs on the CPU: `--field densityGradient_a momentum_a`; else by `lamina meanfield`) | 1, 6, 3, 3, 3, 3 |
| `.a_velQ`, `.a_velHelicity`, `.a_velCurlFree`, `.a_velRot` | When asked for: the Q-criterion, the helicity, the Helmholtz parts of the velocity | 1, 1, 3, 3 |

## The manifest

Each output keeps one record of how its parts were made, `<output root>.manifest.json`, with a section per part:

- `run`: written by the drivers after a run that finished and wrote every file its plan names (`--list-outputs`):
  the program and its size and time, the run's arguments, the size and time of each file it read (the snapshot, the
  initial positions, a points file) and of each file it wrote. A later step can see from it whether the run's grids
  are still the ones that run wrote (`./lamina manifest check-run -- <command>`), and the drivers do not run a
  snapshot again while it holds for the command they would run (docs/tng.md, *Run logs*).
- `meanfield`: the mean-field grids (`./lamina meanfield`) and the velocity (and density) grid they were made from.
- `coarse`: per level, the coarse copies (`./lamina coarse`) and the full grids they were made from.
- `bricks`: the fast-read copies (`./lamina bricks`) and the grids they copy (size and time of each).

The fast-read copy of a grid, `bricks/<prefix>.<suffix>` beside the output, holds the same bytes as 32³ bricks:
the bricks in C order (x slowest), each brick's cells in C order, a cell's values together, the last brick along an
axis padded with zero cells where 32 does not divide the grid. Brick (bx, by, bz) starts at
((bx·nb + by)·nb + bz)·32³ cells, nb = ⌈n/32⌉ bricks a side, so a plane across any axis is nb² reads of one brick each
(for a 1024³ float32 grid about 128 MB, where a z-plane of the grid file is a pass over all 4.3 GB). Explore reads a
copy only while the manifest vouches for it; deleting the `bricks/` folder drops them.

A step that finds its section no longer matching the files makes its part again and rewrites only that section; the
file is written whole under a folder lock, so steps running side by side keep each other's sections.
`./lamina manifest <output root>` prints it. Outputs from before the manifest have `<output root>.meanfield.json`
and `coarse<L>/<prefix>.coarse.json` instead: these are still read, and removed when the step writes its section.

## The void catalogue

After a run that wrote the density, the drivers run `./lamina voids <output root>` (`VOIDS=0`: not; see
[building.md](building.md) for `make lamina`). It writes `<output root>.voids_gatenone.h5` (`_avg<k>` in the name when
the grid was averaged in k^3-cell blocks to fit in memory): the minima of the density contrast smoothed at 10 cells of a
512^3 grid of the box, under `voids/` (cell `coords`, `positions_mpc`, Hessian `eigenvalues` (from double-precision
transforms; `--python`: float32, as Python), `semi_axes` and `r_eff_mpc` at half the depth, `r_v_cells` where the
shell-mean contrast first rises through 0, `r_v_delta08_cells` where the enclosed contrast rises through -0.8
(`raw08_r_cells` on the raw density), `well_resolved`, `distinct`), and under `extrema/` the other fields' own: the
velocity divergence's and the potential's maxima and the single-stream regions. The settings it was built with are
attributes of the file; a run that changes the grids makes `./lamina voids` build it again, and `--python` writes the
Python pipeline's catalogue. `--smoothing fourier` applies the same truncated Gaussian kernel in Fourier space (periodic
boxes; the double-precision result rounded once, where the default float32 passes round at every pass; `_fourier` in
the name, `smoothing` among the attributes); the default, `real`, is the Python pipeline's. `well_resolved` marks the
underdense minima whose curvature semi-axes, 2/√|eigenvalue|, are at least a cell long and within a factor of 10 of one
another, whatever the void's size. `--gate ellipsoid`, the default until 22 December 2026, also leaves out those with a
semi-axis over 10 smoothing lengths or half the box, which are the largest voids (TNG300-3 at z = 0, 5.9 Mpc: 400
distinct voids, 573 without that limit). Its file is `<output root>.voids.h5`, so catalogues from before stay as they
are, and neither gate's file is read for the other. Explore draws both smoothings, and the figure scripts take their
voids from it (the void statistics through the `lamina` tables, the shape and field scripts through
`dtfelib.lamina.voids_of`).

Where the grids' folder is not writable, and for every catalogue the app builds (Explore's outlines, the Runs tab's
*Build void catalogue*, the Plots tab's *Void catalogue build*), the file goes in lamina's cache instead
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
`plot_phi_delta` draws a table `./lamina phi-voids` writes to a temporary folder for each snapshot (random bands
seeded per snapshot, so nothing is kept): the match of the potential's maxima to the voids (a maximum within one
R_v of a void centre is in that void; `--match-cells` the old fixed cell distance), the contrast at the maxima, the
stacked shell profile around them, and the planes through the maxima it draws.
`plot_velDiv_den` draws a table `./lamina veldiv` writes to a temporary folder for each snapshot: the slopes of the
divergence against the contrast, the linear regime's Pearson coefficient and residual spread, linear theory's slope,
the scatter sample (seeded per snapshot) and the middle planes of the contrast, the divergence and the residual.
The linear theory in the `lamina` tables (veldiv, spectrum, profiles, environment, population) takes Omega_m,
Omega_Lambda and h from the snapshot header (`Omega0`, `OmegaLambda`, `HubbleParam`; Planck 2015 for what it lacks)
and records them (`omega_m`, `omega_lambda`, `hubble_h`, `cosmology` = header, planck2015 or header+planck2015).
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
`./lamina basins`, `./lamina convergence --pair` and `./lamina anti-halos` (`plot_void_basins`, `plot_void_pairs`,
`plot_anti_halos`: these keep their table beside the figures), `./lamina zoom --report` (`plot_zoom`: `cluster.json` in
the zoom's folder),
`./lamina pointmaps plane|stack` (`plot_pointeval*`: point-evaluated planes, a stack's slices and slab means), and
`./lamina redshifts` (a simulation's snapshot -> redshift table, each snapshot folder's own header redshift and the
box; `dtfelib.config` reads the box of a simulation it does not list and checks the ladder through it).

## Box sets

`./lamina box-set <folder>` ([tng.md](tng.md#many-boxes-lamina-box-set)) writes:

| File | Holds |
| --- | --- |
| `set.json` | The set's settings, seeds and `--keep` |
| `box-<seed>/` | A twin folder (`twin.json`, `output/`, and `ics/`, `snapdir_NNN/ps_output.*` with `--keep`), and `logs/` with every step's log |
| `box-<seed>/tables/zZ_sS_population.h5`, `..._profiles.h5`, `..._voids.h5` | The box's void size functions, stacked profiles and catalogue at redshift Z, smoothed over S Mpc |
| `combined/zZ_sS.h5` | The set together, such as `z0.00_s5.91.h5` |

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
| `seeds`, `voids_per_box`, `single_stream_per_box` | Per box |

## Point outputs

`--sample-points FILE` writes one record per point (`.pts_den`, `.pts_vel`, ...) instead of grids; see
[running.md](running.md#values-at-any-points).

## Writing and progress

Every output is written as `<file>.part.<pid>` and the set is renamed into place after the last file. If the output
folder is gone by then, the program waits `LAMINA_OUTPUT_WAIT` seconds, writes the set to `$TMPDIR/dtfe-rescue/`,
prints the `mv` command that puts it in place and exits with status 3. While a run goes it keeps
`<output root>.runlog.progress`, a small JSON file with the phase, the time left and the memory.
