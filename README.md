# Lamina

Lamina turns the particles of a cosmological simulation into continuous density and velocity fields, on a grid or
at any set of points. It has two estimators, both built on Delaunay tessellations, in 2D and 3D:

- **DTFE**, the Delaunay Tessellation Field Estimator ([Schaap & van de Weygaert 2000][schaap2000];
  [van de Weygaert & Schaap 2009][vdws2009]), run by the program `DTFE`. It tessellates the particles where they
  are, so the resolution follows the particles from voids to clusters with no smoothing length to choose. Use it
  for any point set: a simulation, a galaxy survey, any quantity known at a set of points. It extends the DTFE
  public software of [Cautun & van de Weygaert (2011)][cautun2011].
- **PS-DTFE**, the phase-space DTFE ([Feldbrugge 2024][feldbrugge2024]), run by the program `PS-DTFE`. It
  tessellates the particles at their initial positions and follows each tetrahedron to where the simulation moved
  it. Where the dark-matter sheet has folded it resolves each stream separately, and gives the stream count, the
  velocity dispersion and the caustics besides the density and velocity. It needs every particle's initial
  position.

Around the two programs: exact cell averages, zoom regions and point evaluation, an automatic split of large
boxes to fit the memory, resumable runs, a tessellation cache, batch drivers for IllustrisTNG snapshots, the Python
package `dtfelib` and a desktop app.

The programs read any Gadget (binary or HDF5) or text particle file. The batch drivers, the figure scripts in
`python/plot/` and the void analysis (voids from the density minima, their profiles, size function and fate) are
written for the IllustrisTNG dark-matter runs, the worked example throughout; see [docs/tng.md](docs/tng.md).

![The 2D Delaunay tessellation of particles from a cosmological simulation](figures/DTFE_filament.png)

*The 2D Delaunay tessellation of a set of particles from a cosmological simulation. Courtesy: Willem Schaap.*

## Install

You need macOS or Linux, a C++20 compiler with OpenMP, and GSL, Boost, CGAL, MPFR, GMP, HDF5 and FFTW. One script
installs what is missing, builds both programs, `./lamina` (voids, slice stacks and the other analysis tools) and the
app `./lamina-app`, and sets up `dtfelib`:

```bash
./scripts/install.sh
```

Or by hand, on macOS with Homebrew or on Ubuntu/Debian:

```bash
brew install gsl boost cgal mpfr gmp hdf5 fftw llvm libomp                     # macOS
sudo apt-get install build-essential libgsl-dev libboost-all-dev libcgal-dev \
    libmpfr-dev libhdf5-dev libgmp-dev libfftw3-dev                            # Ubuntu, Debian

make DTFE PS-DTFE -j8
make lamina -j8                    # voids, slice stacks, coarse copies, hi-res slices, merges (C++20)
python3 -m pip install -e python   # dtfelib (Python 3.10+, numpy, h5py, scipy, matplotlib)
```

[docs/building.md](docs/building.md) has the other Linux distributions and the build options (double precision,
2D, the shared library).

## A first run

`demo/z0_64.gadget` is a small Gadget snapshot of a periodic box at z = 0 (its velocities are not usable):

```bash
./DTFE demo/z0_64.gadget z0_64 --grid 64 --periodic --field density density_a
```

This writes `z0_64.den`, the density at each cell centre, and `z0_64.a_den`, its average over each cell, both
raw float32 in units of the mean density:

```python
import numpy as np
rho = np.fromfile("z0_64.a_den", dtype=np.float32).reshape(64, 64, 64)
```

PS-DTFE needs initial positions, which the demo lacks. `./lamina demo-snapshot` writes a test snapshot with them,
32^3 particles in a 100 Mpc box displaced so that up to 27 streams overlap (the same particles as
`tests/generate_ps_test_data.py`, which the tests use):

```bash
./lamina demo-snapshot --out waves.hdf5 --crossed-waves
./PS-DTFE waves.hdf5 waves --grid 64 --periodic --mpc-unit 1 --field density_a dispersion_a
```

`./PS-DTFE -h` lists the common options and `--full-help` all of them.

## The app

```bash
scripts/gui.sh                    # or Lamina in Applications, after scripts/install_gui_app.sh
```

The app (`./lamina-app`, Qt 6) downloads and merges IllustrisTNG data, makes simulations of its own, runs either program on
their snapshots or on any snapshot file, and shows the grids as maps and in 3D. Its first start asks for the data folder
and offers a demo run. [docs/launcher.md](docs/launcher.md) is its guide.

## Documentation

| Page | What it covers |
| --- | --- |
| [docs/building.md](docs/building.md) | Dependencies per platform, `install.sh`, build options |
| [docs/running.md](docs/running.md) | Exact and Sampled averages, device, run mode, memory, caches, resume, point evaluation |
| [docs/output-files.md](docs/output-files.md) | Every output file and its format, reading them with `dtfelib` |
| [docs/environment.md](docs/environment.md) | Environment variables |
| [docs/tng.md](docs/tng.md) | IllustrisTNG: download, batch drivers, pipeline, analysis, dark-matter-only (DMO) runs and zooms, slice stacks |
| [docs/quijote.md](docs/quijote.md) | Quijote's 1000 Mpc/h boxes: download, set-up, running on them |
| [docs/cluster.md](docs/cluster.md) | Slurm clusters (Snellius, Hábrók): setup with EESSI, job scripts, DMO runs over several jobs |
| [docs/launcher.md](docs/launcher.md) | The app: what each tab does, keys and mouse |
| [docs/developing.md](docs/developing.md) | Tests, conventions, how to add a command, how Explore works and developer switches |
| [docs/credits.md](docs/credits.md) | The people, programs, papers and data behind Lamina |
| [CHANGES.md](CHANGES.md) | Which commit changed which results, and what to make again |

## Tests

```bash
make check                    # a quick test of both programs, after a build
tests/ci_suite.sh core        # every CPU suite, as CI runs it
```

## Citing

If you use Lamina, cite the methods you use: [Schaap & van de Weygaert (2000)][schaap2000] for DTFE,
[Feldbrugge (2024)][feldbrugge2024] for PS-DTFE, [Powell & Abel (2015)][powell2015] for the exact cell averages,
and the DTFE public software it builds on, [Cautun & van de Weygaert (2011)][cautun2011].
[CITATION.cff](CITATION.cff) lists them with Lamina itself, and [docs/credits.md](docs/credits.md) names the work
behind the other main methods.

## Contributors

* **Marius Cautun** (Kapteyn Astronomical Institute, Durham University, Leiden University): the DTFE public
  software, code and documentation.
* **Rien van de Weygaert** (Kapteyn Astronomical Institute): discussions about the method and implementation.
* **Luuk Westerhoek** (Kapteyn Astronomical Institute, University of Groningen): the phase-space DTFE, the exact
  and point evaluation methods, automatic memory management and the analysis pipeline.

[docs/credits.md](docs/credits.md) names the main others whose ideas, programs and data Lamina uses.

## Licence

Lamina is free software under the GNU General Public License, version 3 or (at your option) any later version: see
[LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT). Bundled code keeps its own licence: the k-d tree kdtree2
([src/kdtree/LICENSE](src/kdtree/LICENSE)), r3d (the Los Alamos notice in `third_party/r3d/r3d.c`) and metal-cpp
([third_party/metal-cpp/LICENSE.txt](third_party/metal-cpp/LICENSE.txt)).

[schaap2000]: https://ui.adsabs.harvard.edu/abs/2000A%26A...363L..29S/abstract
[vdws2009]: https://ui.adsabs.harvard.edu/abs/2009LNP...665..291V/abstract
[cautun2011]: https://ui.adsabs.harvard.edu/abs/2011arXiv1105.0370C/abstract
[feldbrugge2024]: https://arxiv.org/abs/2402.16234
[powell2015]: https://arxiv.org/abs/1412.4941
