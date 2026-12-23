#!/bin/bash -l
# A lattice twin evolved by Gadget-4 on a Slurm cluster, one job after another until it reaches the last output.
#
#   sbatch scripts/cluster/twin_gadget4.sbatch <twin folder> [lamina twin options]
#   e.g. sbatch -p regular scripts/cluster/twin_gadget4.sbatch /scratch/$USER/twin624 --sim TNG300 \
#            --redshifts-of /scratch/$USER/TNG300/TNG300-3-Dark --snaps 0,4,17,25,33,40,50,67,99
#
# The first job writes the twin's settings, builds Gadget-4 for its Config.sh (scripts/cluster/build.sh gadget4)
# and makes the initial conditions with monofonIC. Gadget-4 then runs with srun on the job's tasks and stops with
# restart files shortly before the job's time limit; 'lamina twin' exits 75 and this script submits the next job
# (same partition, nodes, tasks, memory and time), which continues from the restart files. Set LAMINA_REPO (default
# ~/Lamina) and, if not ~/lamina-tools, LAMINA_TOOLS; LAMINA_TWIN_MAX_JOBS (default 10) caps the chain.
# Before the first job: scripts/cluster/build.sh fetch (login node), then build.sbatch (or build.sh all).
#
# The numbers below suit the 624^3 TNG300 twin on one node: Hábrók's regular nodes have 128 cores and 512 GB
# (10 days at most), Snellius' genoa nodes 192 cores and 384 GB (5 days). Gadget-4 needs ~120 GB with the 2x mesh.
#SBATCH --job-name=lamina-twin
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=5-00:00:00
#SBATCH --output=%x-%j.log
set -uo pipefail

twin="${1:?give the twin folder, then the lamina twin options}"
shift
REPO="${LAMINA_REPO:-$HOME/Lamina}"
TOOLS="${LAMINA_TOOLS:-$HOME/lamina-tools}"
# shellcheck disable=SC1091
. "$REPO/scripts/cluster/env.sh" || exit 1
"$REPO/lamina" resources

mkdir -p "$twin" || exit 1
more=()
if [ -d "$twin/output/restartfiles" ] && [ -f "$twin/gadget4/ranks" ]; then
    more+=(--continue)                                  # a later job: from Gadget-4's restart files
else
    "$REPO/lamina" twin "$twin" "$@" --write-only --reuse-ics || exit 1   # (over the snapshots of a job without restart files)
    [ -f "$twin/ics/ics.hdf5" ] && more+=(--reuse-ics)   # (made by an earlier job that stopped before Gadget-4)
fi
"$REPO/scripts/cluster/build.sh" gadget4 "$twin/gadget4/Config.sh" || exit 1

"$REPO/lamina" twin "$twin" "$@" --monofonic "$TOOLS/bin/monofonIC" --gadget4 "$twin/gadget4/Gadget4" ${more[@]+"${more[@]}"}
rc=$?
# shellcheck disable=SC1091
[ "$rc" -eq 75 ] && . "$REPO/scripts/cluster/next_job.sh" && next_job "$0" "$twin" "$@"
exit "$rc"
