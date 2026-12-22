#!/usr/bin/env bash
# Build Lamina and the programs its twins use on a Slurm cluster (Snellius, Hábrók, ...), with the modules of
# scripts/cluster/env.sh.
#
#   scripts/cluster/build.sh fetch               download monofonIC and Gadget-4's sources, and CLASS for monofonIC
#                                                (on a login node: compute nodes often have no internet)
#   scripts/cluster/build.sh lamina              ./DTFE, ./PS-DTFE and ./lamina in this checkout
#   scripts/cluster/build.sh monofonic           monofonIC -> $LAMINA_TOOLS/bin/monofonIC
#   scripts/cluster/build.sh gadget4 CONFIG.sh   Gadget-4 for one twin: the Config.sh 'lamina twin' wrote, the program
#                                                beside it (<twin>/gadget4/Gadget4); skipped when it is newer
#   scripts/cluster/build.sh all                 lamina and monofonic (fetching what is missing)
#
# The codes are compiled for the CPU they are built on (-march=native, monofonIC included): build on a compute node of
# the partition you will run on, e.g. with scripts/cluster/build.sbatch, or set LAMINA_ARCH_FLAGS (e.g.
# -march=x86-64-v3) for Lamina's programs. LAMINA_TOOLS (default ~/lamina-tools) holds the sources and the programs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
TOOLS="${LAMINA_TOOLS:-$HOME/lamina-tools}"
JOBS="${LAMINA_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
MONOFONIC_GIT="${LAMINA_MONOFONIC_GIT:-https://bitbucket.org/ohahn/monofonic.git}"
GADGET4_GIT="${LAMINA_GADGET4_GIT:-https://gitlab.mpcdf.mpg.de/vrs/gadget4.git}"

say() { echo "lamina build: $*" >&2; }
die() { say "$*"; exit 1; }

env_loaded() {
    [ -n "${LAMINA_CLUSTER_ENV:-}" ] && return 0
    # shellcheck disable=SC1091
    . "$HERE/env.sh" || die "the modules did not load (scripts/cluster/env.sh)"
}

fetch_one() {   # fetch_one NAME URL
    local dir="$TOOLS/src/$1"
    if [ -d "$dir/.git" ]; then
        say "$1: sources in $dir (git pull to update)"
    else
        mkdir -p "$TOOLS/src"
        say "$1: cloning $2"
        git clone --depth 1 "$2" "$dir" || die "$1: cannot clone $2 (no internet here? run 'build.sh fetch' on a login node)"
    fi
}

build_lamina() {
    env_loaded
    say "lamina: make DTFE PS-DTFE lamina in $REPO ($JOBS jobs)"
    local arch=()
    [ -n "${LAMINA_ARCH_FLAGS:-}" ] && arch=("ARCH_FLAGS=$LAMINA_ARCH_FLAGS")
    make -C "$REPO" -j "$JOBS" ${arch[@]+"${arch[@]}"} DTFE PS-DTFE lamina
    "$REPO/lamina" resources >&2 || true
}

configure_monofonic() {
    env_loaded
    command -v cmake >/dev/null || die "monofonIC: no cmake (module load CMake)"
    [ -d "$TOOLS/src/monofonic" ] || fetch_one monofonic "$MONOFONIC_GIT"
    local src="$TOOLS/src/monofonic" bld="$TOOLS/build/monofonic" offline=()
    # CMake downloads CLASS (the transfer function) while configuring: once there, later builds need no internet
    [ -d "$bld/_deps/class-src" ] && offline=(-DFETCHCONTENT_FULLY_DISCONNECTED=ON)
    # no MPI (lamina twin starts it as one process with threads) and no PANPHASIA (TNG's twins use NGENIC; it would
    # download more sources)
    cmake -S "$src" -B "$bld" -DCMAKE_BUILD_TYPE=Release -DENABLE_MPI=OFF -DENABLE_PANPHASIA=OFF ${offline[@]+"${offline[@]}"} \
          -DCMAKE_CXX_FLAGS="-DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX" >&2
}

build_monofonic() {
    configure_monofonic
    local bld="$TOOLS/build/monofonic"
    cmake --build "$bld" -j "$JOBS" >&2
    mkdir -p "$TOOLS/bin"
    local exe
    exe="$(find "$bld" -maxdepth 2 -type f -name monofonIC -perm -u+x | head -n 1)"
    [ -n "$exe" ] || die "monofonIC: built, but no monofonIC program in $bld"
    cp -f "$exe" "$TOOLS/bin/monofonIC"
    say "monofonIC: $TOOLS/bin/monofonIC"
}

build_gadget4() {   # build_gadget4 CONFIG.sh
    local config="${1:-}"
    [ -f "$config" ] || die "gadget4: give the Config.sh that 'lamina twin' wrote (<twin>/gadget4/Config.sh)"
    config="$(cd "$(dirname "$config")" && pwd)/$(basename "$config")"
    local dir; dir="$(dirname "$config")"
    if [ -x "$dir/Gadget4" ] && [ "$dir/Gadget4" -nt "$config" ]; then
        say "gadget4: $dir/Gadget4 is newer than its Config.sh: kept"
        return 0
    fi
    env_loaded
    command -v mpicxx >/dev/null || die "gadget4: no mpicxx (the foss toolchain's Open MPI)"
    [ -d "$TOOLS/src/gadget4" ] || fetch_one gadget4 "$GADGET4_GIT"
    say "gadget4: building $dir/Gadget4 with $config"
    # Gadget-4 finds GSL, FFTW and HDF5 through CPATH / LIBRARY_PATH (env.sh); its Generic-gcc build is mpicxx -O3
    # -march=native. (Its Makefile compares SYSTYPE with a quoted string, so the value carries the quotes.)
    make -C "$TOOLS/src/gadget4" -j "$JOBS" SYSTYPE='"Generic-gcc"' CONFIG="$config" EXEC="$dir/Gadget4" \
         BUILD_DIR="$dir/build" >&2
    [ -x "$dir/Gadget4" ] || die "gadget4: no $dir/Gadget4 after make"
    say "gadget4: $dir/Gadget4"
}

case "${1:-}" in
    fetch) fetch_one monofonic "$MONOFONIC_GIT"; fetch_one gadget4 "$GADGET4_GIT"; configure_monofonic ;;
    lamina) build_lamina ;;
    monofonic) build_monofonic ;;
    gadget4) build_gadget4 "${2:-}" ;;
    all) build_lamina; build_monofonic ;;
    -h|--help|"") sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; [ -n "${1:-}" ] ;;
    *) die "unknown step '$1' (fetch, lamina, monofonic, gadget4 CONFIG.sh, all)" ;;
esac
