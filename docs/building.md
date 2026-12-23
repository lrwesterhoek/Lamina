# Building

Lamina runs on macOS (Apple Silicon or Intel) and Linux. It needs a C++20 compiler with OpenMP, and GSL, Boost,
CGAL, MPFR, GMP, HDF5 and FFTW. The GPU path is written in Metal and needs Apple Silicon; elsewhere the programs run
on the CPU.

## The install script

```bash
./scripts/install.sh
```

It installs missing dependencies, builds both programs with the best backend for the machine (Metal on Apple
Silicon, else the CPU), rebuilds any double-precision or 2D pair already built, installs `dtfelib` and sets up the
launcher. A failed compile keeps the previous programs. Its flags (`--cpu`, `--double`, `--jobs N`, `--no-deps`,
`--no-python`, `--no-gui` for a cluster, `--no-app`, `--docker`) are explained by `./scripts/install.sh --help`.
On a cluster without root, build with the cluster's modules instead: `scripts/cluster/build.sh` ([cluster.md](cluster.md)).

## Dependencies by hand

```bash
# macOS
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"   # Homebrew
brew install gsl boost cgal mpfr gmp hdf5 fftw llvm libomp
```

```bash
# Ubuntu, Debian
sudo apt-get update
sudo apt-get install build-essential
sudo apt-get install libgsl-dev libboost-all-dev libcgal-dev libmpfr-dev libhdf5-dev libgmp-dev libfftw3-dev
```

```bash
# Fedora
sudo dnf groupinstall "Development Tools"
sudo dnf install gsl-devel boost-devel CGAL-devel mpfr-devel hdf5-devel gmp-devel fftw-devel
# older RHEL, CentOS
sudo yum groupinstall "Development Tools"
sudo yum install gsl-devel boost-devel CGAL-devel mpfr-devel hdf5-devel gmp-devel fftw-devel
```

Windows: MSYS2's UCRT64 shell, docs/windows.md.

```bash
# Arch, Manjaro
sudo pacman -S base-devel gsl boost cgal mpfr hdf5 gmp fftw
```

The Makefile also uses `tbb` (the parallel Delaunay insert), `libdeflate` (faster tessellation-cache compression) and
c-blosc (`c-blosc`, `libblosc-dev`, `blosc-devel`: the compressed snapshots of [Quijote](quijote.md) and CAMELS) when it
finds them. `dtfelib`, the plot scripts and the tests need Python 3.10 or newer with numpy, h5py, scipy and
matplotlib; the app (`./lamina-app`) needs Qt 6 (`brew install qt`; Debian/Ubuntu `qt6-base-dev`, with
`qt6-base-private-dev qt6-shadertools-dev` for the 3D view on the GPU and `qt6-svg-dev` for saving .svg figures
without Python), which `scripts/install_dependencies.sh` installs.

## Building by hand

On Apple Silicon, with the GPU path:

```bash
make DTFE PS-DTFE METAL=1 -j8
```

On Linux and Intel Macs leave out `METAL=1`. On a Metal build, give `METAL=1` to every later `make DTFE`,
`make PS-DTFE` and `make library` too: a `make` without it rebuilds for the CPU. Then install `dtfelib`; installed
editable, it finds `./DTFE` and `./PS-DTFE` in the repository by itself:

```bash
python3 -m pip install -e python
```

| Option | Effect |
| --- | --- |
| `make deps-check` | Checks every required header and prints the install command for anything missing |
| `DOUBLE=1` | The double-precision pair, `./DTFE-double` and `./PS-DTFE-double` |
| `DIM=2` | The 2D pair, `./DTFE-2d` and `./PS-DTFE-2d` (CPU only) |
| `TBB=0`, `LIBDEFLATE=0`, `BLOSC=0` | Build without those libraries |
| `make library` | The shared library that `demo/examples` links against |
| `make lamina` | `./lamina`, the analysis program (C++20; on the CPU, the tree solver of `twin` and `zoom` also on Apple silicon's GPU; `scripts/install.sh` builds it). `./lamina voids <output>` writes the voids of any grid output (and each field's extrema) next to it (`--status` only says whether a matching catalogue is there), `--python` the Python pipeline's catalogue, and `export` the same catalogue as CSV and HDF5 for other programs (units, descriptions, the settings; `analyze.py export`); `stack`, `columns`, `coarse`, `bricks`, `plane`, `meanfield`, `compare`, `merge`, `ics` and `demo-snapshot` are the slice stacks, their column copies, the coarse copies, the fast-read (bricked) copies, image planes, mean-field grids, deposit A/B, TNG merges, h-free ICs and the demo's synthetic snapshot; `profiles`, `environment`, `population`, `convergence` and `fate` measure the void statistics the `plot_void_*` scripts draw, `basins` which voids grow, merge or are crushed between snapshots (watershed basins of the smoothed density, followed by their particles; [tng.md](tng.md#which-voids-survive-lamina-basins)), `fields` the critical points, eigenvalues and potential the field scripts draw, `correlation` the voids' marked correlations, `phi-voids` how the potential's maxima sit among the voids and `veldiv` the velocity divergence against the contrast, `spectrum` the density power spectrum against linear theory, `shear` the velocity shear's magnitude and triaxiality, `slices` the three middle slices of the density, velocity, divergence and shear magnitude `plot_DTFE.py` maps, `track` the deepest voids followed back in time (merger-tree tracers or member particles), `halos` subhalos along their merger-tree branch (size, shape, spin, mergers, environment; with `--env-smooth`, `--tidal-smooth`, `--voids` and `--shape-iterative` also the smoothed density, the tidal frame with the spin and shape axes against it, the nearest void and its underdense interior, and the iterative shape (unweighted tensor by default, `--shape-weight reduced` for Allgood et al.'s) at every snapshot, with the Power et al. convergence radius; with `--shape-radii`, `--images` and `--tree` the shape against radius (in ellipsoidal shells by default), images of the particles in a frame fixed at the latest shape's axes with the ellipsoids' shadows, and the whole merger tree with the environment at its nodes, which `plot_halo_evolution.py` draws as a filmstrip, a deformation panel, a tree diagram and an animation), `void-halos` the halos in and around the voids (number profiles and bias per mass bin, a census against random spheres, the mass function inside half the void radius by default, `--hmf-radius` and `--hmf-x`), `halo-assembly` the halos' formation redshift, accretion rate and mergers against the nearest void and the cosmic-web class (also ranked at fixed mass) and `phase-halos` the halos in the stream count and collapse classes (the stream count around them in r / R200, their phase-space boundary where the stream count falls most steeply and their splashback radius where the density does (the deepest dip of the log slope beyond 0.8 R200, `--sp-min`; grid and particles; log slopes by a Savitzky-Golay filter as Diemer & Kravtsov 2014, stacked where most halos reach, `--stack-coverage`; a bootstrap band only where the stack has the radius and at least half the draws find one; `--rho-satellites remove` leaves the satellite subhalos' particles out of the density, as Mansfield et al. 2017; `--dk14` also fits Diemer & Kravtsov's 2014 profile to each stacked density and takes the radius where the fitted profile is steepest, as O'Neil et al. 2021 (none where the truncation term adds less than 0.25 to the slope there, so the steepest point is the inner profile meeting the outer term): `fixed` keeps beta and gamma at their values and alpha from the peak height, `free` fits all eight, `none` skips it), the single-stream mass against the mass outside FoF groups; with `--accretion` both radii per bin of the accretion rate (Diemer's Gamma_dyn from the group's M200m by default) beside the fits of More, Diemer & Kravtsov 2015 and Diemer 2020 at the halos' peak height) and `tidal-torque` tidal-torque theory halo by halo as Porciani, Dekel & Hoffman 2002 test it (each halo's particles found by ID in the initial conditions, `--ics`; the Lagrangian patch's inertia tensor and initial spin, the tidal tensor top-hat smoothed at the Lagrangian radius, `--smooth-factor`, from the initial velocities' divergence or `--tidal-from density`; the predicted spin against the initial and the final one, the time linear growth must run to reach the final spin, the inertia axes against the tidal axes, `--scale-scan`) and `satellites` the satellites' orbits from the merger trees (each FoF member and each smaller distinct halo within `--x-max` R200 of a host followed beside the host's main branch: first infall through R200, pericentres and the first apocentre, the class today (infalling, first approach, orbiting, backsplash), mass loss since the peak, pre-processing in another group; at infall the mass ratio, circularity and energy radius, which give Boylan-Kolchin et al.'s 2008 merging time, set against the measured times of the satellites that merged, `--no-merged`; with a density grid the infall directions against the tidal axes at the host, `--web`; stacked per host-mass bin with bootstrap bands over hosts) and `quijote` sets up a downloaded [Quijote](quijote.md) box as a simulation, and `anti-halos` a lattice twin against its mirror universe ([tng.md](tng.md#a-mirror-universe---invert-and-lamina-anti-halos): the mirror's haloes and the voids the same particles fill in the twin, their sizes, shapes and history, the correlation of the two density fields, and with `--voids` the twin's voids matched to them), one HDF5 table each; `twin` makes a lattice twin of a TNG box and `zoom` simulates one of its clusters again with 2 to 8 times the particles per axis ([tng.md](tng.md#zoom-simulations-lamina-zoom)); `run ps|dtfe|pipeline` runs a batch (the run scripts hand their arguments to it), and `runs` lists the earlier runs under a data root from their run logs, as the launcher's Runs browser reads them, and `runs now` the runs going on this machine and its free memory, `critical` one field's minima, saddles and maxima ranked by persistence (Explore's critical points), and `job grids|pipeline|custom|data|plots` a Grids, Pipeline, Custom, Data or Plots job (`job progress` how the run panel reads a step's output, `job queue` the saved run queue's rows, `job texts` the run tabs' wrapped texts, tooltips and presets) worked out from its saved settings (its checks, commands and steps, as the launcher's run tabs) (`./lamina` lists them, `./lamina <command> --help` describes one) |
| `make lamina-app` | `./lamina-app`, the desktop app (Qt 6): the Data, Grids (an IllustrisTNG simulation or a snapshot file of your own), Pipeline and Plots tabs, the run panel and queue, Runs, Running now, Figures, Explore (maps, zoom, figure grid, 3D view on the GPU) and the Setup dialog (first launch, or `--setup`). `scripts/gui.sh` runs it, `scripts/install_gui_app.sh` makes it an application (`Lamina.app`; a `.desktop` entry on Linux) |

Each set builds in object folders of its own, so the sets coexist. `./DTFE --version` prints a program's revision
and build time.
