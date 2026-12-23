# Lamina on Windows

Lamina runs natively on 64-bit Windows 10 and 11: the app (`lamina-app.exe`), `lamina.exe`, `DTFE.exe` and
`PS-DTFE.exe` (with their double and 2D pairs) are built with MSYS2's UCRT64 toolchain (GCC, the same Makefile as on
Linux and macOS). The release's zip needs a processor with AVX2 (about 2015 or later).

## Using the zip

Unzip `Lamina-<version>-windows-x86_64.zip` somewhere you can write (Documents, not Program Files), open the `Lamina`
folder and double-click `lamina-app.exe`. Nothing is installed; delete the folder to remove it. Windows SmartScreen
may say it protected your PC (the programs are not signed): click **More info > Run anyway**. Figures go to
`%USERPROFILE%\Lamina\figures`, the analysis caches to `%LOCALAPPDATA%\Lamina\cache`.

## What differs from Linux and macOS

- The GPU: the 3D view and Explore's mean-field sums use Direct3D 11 through Qt's RHI (`LAMINA_RHI=vulkan` picks
  Vulkan, `LAMINA_RHI=opengl` the 3D view's OpenGL). On an integrated GPU, which shares the computer's memory, and on
  Windows' software renderer the CPU makes the mean-field sums unless `LAMINA_GPU_SUMS=auto` (as on Apple silicon,
  where the GPU on shared memory measured slower). DTFE and PS-DTFE run on the CPU, as on Linux (no Metal).
- Stopping a run: the Stop button and `lamina run`'s Ctrl-C stop gracefully as elsewhere (a partitioned run keeps its
  checkpoint). Windows has no signals between programs, so each program listens for its own stop event.
- The run scripts: the app and `lamina run` start the `scripts/run_*.sh` drivers as `lamina run` itself, so no bash is
  needed to run DTFE, PS-DTFE or the pipeline. Downloading TNG data (`scripts/download_snapshots.sh`) runs in the
  bash and wget the zip carries in `tools\usr\bin` (MSYS2's); a build of your own uses the bash on PATH (MSYS2's or
  Git for Windows').
- Files: grids and caches are read through Windows' memory mapping and positioned reads; paths may hold any Unicode
  character (the programs run with the UTF-8 code page), and be longer than 260 characters where Windows has long
  paths turned on. The programs write and print paths with `/` (Windows reads either). A file another program holds
  open cannot be replaced on Windows: a run writing a grid Explore has open waits a second for it, then says so.
  `--scratch-dir` backs the large grids with files that delete themselves, as elsewhere.

## WSL2

Lamina's Linux build also runs in WSL2 (Ubuntu 24.04): follow docs/building.md's Ubuntu steps inside it, or run the
Linux AppImage there (`--appimage-extract-and-run`). Data on the Windows side (`/mnt/c/...`) reads much slower than
in the WSL2 file system; keep grids in `~` there.

## Building

Install MSYS2 (https://www.msys2.org), open the **MSYS2 UCRT64** shell and install the toolchain and libraries:

```bash
pacman -S make git zip mingw-w64-ucrt-x86_64-{gcc,pkgconf,cgal,boost,hdf5,fftw,gsl,gmp,mpfr,libdeflate,tbb,blosc}
pacman -S mingw-w64-ucrt-x86_64-{qt6-base,qt6-shadertools,vulkan-headers}          # the app
pacman -S mingw-w64-ucrt-x86_64-python-{numpy,h5py,scipy,matplotlib,psutil}        # figures, tests
```

Then, in the repository, as on Linux:

```bash
make DTFE PS-DTFE lamina lamina-app -j8
```

The Makefile sees MSYS2 (`uname`) and builds `.exe` files; the libraries come from `$MINGW_PREFIX` (`/ucrt64`). The
programs run from the UCRT64 shell (its PATH holds the DLLs; set `PYTHONUTF8` to 1 there so the figure scripts and tests
read their files as UTF-8, which the zip's package.env does for you); `scripts/package/windows_zip.sh` packs a folder that runs
anywhere (docs/packaging.md). From Linux, `make TARGET_OS=windows CC_OVERRIDE=x86_64-w64-mingw32-g++-posix
WIN_PREFIX=<the libraries' prefix>` cross-builds the command-line programs (how they were first built).

The Windows code is `src/posix_compat.h` (what each source includes in place of the POSIX headers: on Linux and
macOS the system's own) and `src/win_compat.cc` (processes, stop events, memory mapping, file locks, disk space,
memory size), with `src/win/` holding the programs' manifest (UTF-8, long paths, high-DPI). The release workflow
(`.github/workflows/release.yml`) builds and packs the zip on GitHub's Windows runner, starts every program from it and runs the
demo; the tests are run by hand, `bash tests/ci_suite.sh build core` in the UCRT64 shell.
