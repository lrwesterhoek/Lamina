# Building

Lamina runs on macOS (Apple Silicon or Intel) and Linux. It needs a C++20 compiler with OpenMP, and GSL, Boost,
CGAL, MPFR, GMP, HDF5 and FFTW.

## The install script

```bash
./scripts/install.sh
```

It installs missing dependencies, builds the programs, rebuilds any double-precision or 2D pair already built, installs
`dtfelib` and sets up the app. A failed compile keeps the previous programs. Its flags (`--double`, `--jobs N`,
`--no-deps`, `--no-python`, `--no-gui` for a cluster, `--no-app`, `--docker`) are explained by
`./scripts/install.sh --help`.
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

```bash
# Arch, Manjaro
sudo pacman -S base-devel gsl boost cgal mpfr hdf5 gmp fftw
```

Windows: MSYS2's UCRT64 shell, [windows.md](windows.md).

The Makefile also uses `tbb` (the parallel Delaunay insert), `libdeflate` (faster tessellation-cache compression) and
c-blosc (`c-blosc`, `libblosc-dev`, `blosc-devel`: the compressed snapshots of [Quijote](quijote.md) and CAMELS) when it
finds them. `dtfelib`, the plot scripts and the tests need Python 3.10 or newer with numpy, h5py, scipy and
matplotlib; the app (`./lamina-app`) needs Qt 6 (`brew install qt`; Debian/Ubuntu `qt6-base-dev`, with
`qt6-base-private-dev qt6-shadertools-dev` for the 3D view on the GPU, `qt6-svg-dev` for saving .svg figures and
`qt6-image-formats-plugins` for .tif), which `scripts/install_dependencies.sh` installs.

## Building by hand

```bash
make DTFE PS-DTFE lamina -j8
```

On Apple Silicon `./lamina` gets the GPU code of its [zoom simulations](tng.md#zoom-simulations-lamina-zoom) by itself.
Then install `dtfelib`; installed editable, it finds `./DTFE` and `./PS-DTFE` in the repository by itself:

```bash
python3 -m pip install -e python
```

| Option | Effect |
| --- | --- |
| `make` | The three programs above |
| `make deps-check` | Checks every required header and prints the install command for anything missing |
| `DOUBLE=1` | The double-precision pair, `./DTFE-double` and `./PS-DTFE-double` |
| `DIM=2` | The 2D pair, `./DTFE-2d` and `./PS-DTFE-2d` |
| `TBB=0`, `LIBDEFLATE=0`, `BLOSC=0` | Build without those libraries |
| `BUILD_MODE=debug`, `ARCH_FLAGS=...`, `EXTRA_FLAGS=...` | An unoptimised build with symbols, CGAL's own checks and the sanitizers, for another processor (default: this one), with more compiler flags. Other values than the last build's compile everything again |
| `make library` | The shared library that `demo/examples` links against |
| `make lamina` | `./lamina`, the analysis program (C++20): `./lamina --help` lists its commands, `./lamina <command> --help` explains one |
| `make lamina-app` | `./lamina-app`, the desktop app (Qt 6; [launcher.md](launcher.md)) |

Each set builds in object folders of its own, so the sets coexist. `./DTFE --version` prints a program's revision
and build time.

## The app

```bash
scripts/gui.sh                    # starts the app; builds ./lamina and ./lamina-app first when they are missing
scripts/install_gui_app.sh        # Lamina in Applications and on the Desktop (Linux: a .desktop entry)
```

On macOS the installed Lamina asks once for Full Disk Access, which iCloud Drive and external disks need. It runs a
copy of `./lamina-app` in `~/Library/Application Support/Lamina/Lamina.app` and renews it after each build. With
`--standalone` the copy holds Qt and its other libraries, so it runs without Homebrew.
