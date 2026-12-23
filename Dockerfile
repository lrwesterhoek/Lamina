# DTFE / PS-DTFE build image (Ubuntu). Builds BOTH binaries (CPU-only; the Metal GPU path is
# macOS-only) and runs the fast test battery as a build sanity stage, so a successful
# `docker build` is a known-good toolchain + build + smoke-tested binaries.
#
#   docker build -t dtfe .
#   docker run --rm -v $PWD/data:/data dtfe /opt/dtfe/PS-DTFE /data/snap.hdf5 /data/out \
#       --grid 128 --periodic --field density --mpc-unit 1
#
# License: GPL-3.0 (see LICENSE) -- this Dockerfile only packages the build.

FROM ubuntu:24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive

# the documented dependency set (docs/building.md): GSL, Boost, CGAL (+GMP/MPFR),
# HDF5, FFTW, libdeflate (optional, the cache's codec), c-blosc (optional, compressed snapshots), Qt 6 for the app
# (lamina-app), plus python3 with numpy/h5py for the test battery
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        make \
        libgsl-dev \
        libboost-all-dev \
        libcgal-dev \
        libtbb-dev \
        libmpfr-dev \
        libhdf5-dev \
        libgmp-dev \
        libfftw3-dev \
        libdeflate-dev \
        libblosc-dev \
        pkg-config \
        python3 \
        python3-numpy \
        python3-h5py \
        python3-scipy \
        python3-matplotlib \
        python3-pip \
        qt6-base-dev \
        qt6-svg-dev \
        libgl-dev \
        libxkbcommon0 libfontconfig1 libdbus-1-3 libegl1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# the suites compare the C++ against the old Python (tests/reference), which needs Python 3.13 or later, numpy 2
# and PySide6, as in CI (.github/workflows/ci.yml): a Python of its own beside Ubuntu's 3.12
RUN pip3 install --break-system-packages --no-cache-dir uv \
    && uv venv --python 3.13 /opt/py \
    && uv pip install --python /opt/py/bin/python --no-cache numpy scipy h5py hdf5plugin matplotlib psutil pillow PySide6-Essentials
ENV PYTHON=/opt/py/bin/python PATH=/opt/py/bin:$PATH

WORKDIR /opt/dtfe
COPY . .

# build the three binary pairs CPU-only (single, DOUBLE=1, DIM=2), through the same script CI uses
# (tests/ci_suite.sh: one suite list for both, so they cannot drift). -march=native does not exist
# on all builders -> the image builds for a generic CPU (override with --build-arg ARCH_FLAGS=...).
ARG ARCH_FLAGS="-mtune=generic"
RUN set -eux; ARCH_FLAGS="$ARCH_FLAGS" tests/ci_suite.sh build

# ---- the test battery must pass for the image to exist ----
# Every CPU suite against the single pair, again against the double pair (all but face_sweep_check,
# interlacing_check, pm_force_check and view_kernels_check, which read no precision), and the 2D suite. The
# standard-DTFE regression compares with the reference stored in the repo
# (tests/reference/regression_periodic.txt): a periodic set without Delaunay ties, so every CGAL
# builds the same tessellation, compared to 3e-4 relative (tests/run_tests.py says why). A
# non-periodic reference differs by ~1.6 between macOS and Linux (dummy-point ties at the hull).
# The suites' grids under /tmp go in the same step, so no layer of the image holds them.
RUN set -eux; tests/ci_suite.sh core double 2d; rm -rf /tmp/dtfe*

# default entrypoint just documents the two binaries
CMD ["/bin/sh", "-c", "echo 'DTFE image: binaries at /opt/dtfe/DTFE and /opt/dtfe/PS-DTFE (+ -double, -2d; run with --help for options)'"]
