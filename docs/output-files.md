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
Python pipeline's catalogue. Explore draws both.

## Point outputs

`--sample-points FILE` writes one record per point (`.pts_den`, `.pts_vel`, ...) instead of grids; see
[running.md](running.md#values-at-any-points).

## Writing and progress

Every output is written as `<file>.part.<pid>` and the set is renamed into place after the last file. If the output
folder is gone by then, the program waits `DTFE_OUTPUT_WAIT` seconds, writes the set to `$TMPDIR/dtfe-rescue/`,
prints the `mv` command that puts it in place and exits with status 3. While a run goes it keeps
`<output root>.runlog.progress`, a small JSON file with the phase, the time left and the memory.
