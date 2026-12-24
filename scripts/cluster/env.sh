# shellcheck shell=bash
# Lamina's software on a Slurm cluster: source this before building or running ('. scripts/cluster/env.sh').
#
# It loads a compiler, MPI and the libraries Lamina, monofonIC and Gadget-4 need from EESSI (the European software
# stack, on Snellius and Hábrók alike: one GCC 14 / Open MPI / HDF5 / CGAL set for both), picking each module of the
# toolchain from what the cluster offers. Settings, as environment variables:
#   LAMINA_EESSI=2025.06     the EESSI version (module EESSI/<version>, else /cvmfs/software.eessi.io)
#   LAMINA_TOOLCHAIN=2025b   the foss toolchain: 2025b (GCC 14.3.0), 2025a, 2024a, 2023b, 2023a
#   LAMINA_MODULES="..."     the modules to load instead (a site's own stack), e.g. "2023.01 foss/2023a Boost CGAL GSL HDF5"
#   LAMINA_ENV_QUIET=1       no summary line
# Build and run with the same settings: the programs are linked against these libraries.

lamina_cluster_env() {
    local eessi="${LAMINA_EESSI:-2025.06}" tc="${LAMINA_TOOLCHAIN:-2025b}" gcc m name pick missing=""
    case "$tc" in
        2025b) gcc=14.3.0 ;; 2025a) gcc=14.2.0 ;; 2024a) gcc=13.3.0 ;; 2023b) gcc=13.2.0 ;; 2023a) gcc=12.3.0 ;;
        *) echo "lamina env: unknown LAMINA_TOOLCHAIN '$tc' (2025b, 2025a, 2024a, 2023b or 2023a)" >&2; return 1 ;;
    esac
    if ! type module >/dev/null 2>&1; then
        echo "lamina env: no 'module' command here (Lmod): load the modules by hand or set LAMINA_MODULES" >&2
        return 1
    fi
    if [ -n "${LAMINA_MODULES:-}" ]; then
        # shellcheck disable=SC2086
        module load $LAMINA_MODULES || return 1
    else
        if [ -z "${EESSI_VERSION:-}" ]; then
            if module -t avail "EESSI/$eessi" 2>&1 | grep -q "^EESSI/$eessi"; then
                module load "EESSI/$eessi" || return 1
            elif [ -r "/cvmfs/software.eessi.io/versions/$eessi/init/lmod/bash" ]; then
                # shellcheck disable=SC1090
                . "/cvmfs/software.eessi.io/versions/$eessi/init/lmod/bash" || return 1
            else
                echo "lamina env: EESSI $eessi is not on this computer (no module EESSI/$eessi, no /cvmfs/software.eessi.io):" \
                     "set LAMINA_MODULES to the site's modules" >&2
                return 1
            fi
        fi
        # the toolchain (GCC, Open MPI, FFTW) and its compiler wrappers, which link against EESSI's libraries
        module load "buildenv/default-foss-$tc" || return 1
        # each library: the newest module built with this toolchain's GCC (or with its MPI, for HDF5)
        for name in Boost CGAL GSL HDF5 tbb libdeflate Blosc CMake; do
            pick=$(module -t avail "$name/" 2>&1 | sed 's/(.*)$//' |
                   grep -E "^$name/[^ ]*-(GCCcore-$gcc|GCC-$gcc|gompi-$tc|foss-$tc)$" | sort -V | tail -n 1)
            if [ -n "$pick" ]; then
                module load "$pick" || return 1
            else
                missing="$missing $name"
            fi
        done
        case " $missing " in
            *" Boost "*|*" CGAL "*|*" GSL "*|*" HDF5 "*)
                echo "lamina env: no module for:$missing (toolchain foss-$tc, GCC $gcc): try another LAMINA_TOOLCHAIN" >&2
                return 1 ;;
        esac
    fi
    # Compilers find each library's headers and libraries through CPATH / LIBRARY_PATH too (monofonIC's CMake and
    # Gadget-4's Makefile look only in default places); HDF5 built for MPI needs MPI's headers even without MPI
    for m in GSL BOOST CGAL GMP MPFR HDF5 FFTW TBB LIBDEFLATE BLOSC OPENMPI ZLIB; do
        eval "pick=\${EBROOT$m:-}"
        [ -n "$pick" ] || continue
        case ":${CPATH:-}:" in *":$pick/include:"*) ;; *) export CPATH="$pick/include${CPATH:+:$CPATH}" ;; esac
        for d in lib lib64; do
            [ -d "$pick/$d" ] || continue
            case ":${LIBRARY_PATH:-}:" in *":$pick/$d:"*) ;; *) export LIBRARY_PATH="$pick/$d${LIBRARY_PATH:+:$LIBRARY_PATH}" ;; esac
        done
    done
    export LAMINA_CLUSTER_ENV="${LAMINA_MODULES:-EESSI $eessi foss-$tc}"
    if [ -z "${LAMINA_ENV_QUIET:-}" ]; then
        echo "lamina env: $LAMINA_CLUSTER_ENV (g++: $(command -v g++), mpirun: $(command -v mpirun 2>/dev/null || echo none))${missing:+; not found:$missing}" >&2
    fi
}

lamina_cluster_env
