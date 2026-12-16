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
| `tweb`, `vweb` | `.tweb` + `.twebEig`, `.velVweb` + `.velVwebEig` | class (0 void, 1 wall, 2 filament, 3 node) + 3 eigenvalues |
| `dispersion` (PS-DTFE) | `.velDisp` + `.velDispTensor` | trace + 6 (xx xy xz yy yz zz) |
| `scalar`, `scalarGradient` | `.scalar`, `.scalarGrad` | the scalar and its gradient |

```python
import numpy as np
vel = np.fromfile("out.a_vel", dtype=np.float32).reshape(N, N, N, 3)
```

## PS-DTFE's extra files

| File | Holds |
| --- | --- |
| `.streams`, `.a_streams` | The stream count |
| `.hidden_streams` | A bitmask of streams the count misses |
| `.tetTouch` | With the exact deposit: the tetrahedra touching each cell |
| `.a_velDivStreams`, ... | With the face gradient: the stream average's derivatives |
| `.a_massFluxDiv` | With the face gradient: the mass flux divergence |
| `.caustic`, `.causticClass` | With `--ps-caustics`: the caustics |

`--ps-no-stream-average` and `--ps-no-mass-flux` leave the face gradient's extra grids out and lower the run's
memory peak (in a periodic box the mean-flow grids stay the same to the byte).

## The void catalogue

After a run that wrote the density, the drivers run `./lamina voids <output root>` (`VOIDS=0`: not; see
[building.md](building.md) for `make lamina`). It writes `<output root>.voids.h5` (`_avg<k>` in the name when the grid
was averaged in k^3-cell blocks to fit in memory): the minima of the density contrast smoothed at 10 cells of a 512^3
grid of the box, under `voids/` (cell `coords`, `positions_mpc`, Hessian `eigenvalues` (from double-precision
transforms; `--python`: float32, as Python), `semi_axes` and `r_eff_mpc` at half the depth, `r_v_cells` where the
shell-mean contrast first rises through 0, `r_v_delta08_cells` where the enclosed contrast rises through -0.8
(`raw08_r_cells` on the raw density), `well_resolved`, `distinct`), and under `extrema/` the other fields' own: the
velocity divergence's and the potential's maxima and the single-stream regions. The settings it was built with are
attributes of the file; a run that changes the grids makes `./lamina voids` build it again, and `--python` writes the
Python pipeline's catalogue. Explore draws both, and the figure scripts take their voids from it (the void
statistics through the `lamina` tables, the shape and field scripts through `dtfelib.lamina.voids_of`).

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

## Point outputs

`--sample-points FILE` writes one record per point (`.pts_den`, `.pts_vel`, ...) instead of grids; see
[running.md](running.md#values-at-any-points).

## Writing and progress

Every output is written as `<file>.part.<pid>` and the set is renamed into place after the last file. If the output
folder is gone by then, the program waits `LAMINA_OUTPUT_WAIT` seconds, writes the set to `$TMPDIR/dtfe-rescue/`,
prints the `mv` command that puts it in place and exits with status 3. While a run goes it keeps
`<output root>.runlog.progress`, a small JSON file with the phase, the time left and the memory.
