#!/bin/bash -l
# A lattice twin evolved by lamina's own particle-mesh code (--code pm): one node, threads, a few hours at most.
#
#   sbatch scripts/cluster/twin_pm.sbatch <twin folder> [lamina twin options]
#   e.g. sbatch -p regular scripts/cluster/twin_pm.sbatch /scratch/$USER/twin624-pm --sim TNG300 --redshifts 0
#
# monofonIC makes the initial conditions (built by scripts/cluster/build.sh monofonic). A run that does not finish in
# the job's time stops with a restart file; 'lamina twin' exits 75 and this script submits the next job, which goes on
# from it (LAMINA_TWIN_MAX_JOBS, default 10, caps the chain). The 624^3 TNG300 twin takes 33 GB (the 3x mesh). It took 95
# minutes on 10 Mac cores with the solver's first force; the present one is 4 times faster there. Set LAMINA_REPO
# (default ~/Lamina) and, if not ~/lamina-tools, LAMINA_TOOLS.
#SBATCH --job-name=lamina-twin-pm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
set -uo pipefail

twin="${1:?give the twin folder, then the lamina twin options}"
shift
REPO="${LAMINA_REPO:-$HOME/Lamina}"
TOOLS="${LAMINA_TOOLS:-$HOME/lamina-tools}"
# shellcheck disable=SC1091
. "$REPO/scripts/cluster/env.sh" || exit 1
"$REPO/lamina" resources
more=()
if [ -f "$twin/pm/restart.hdf5" ]; then
    case " $* " in *" --continue "*) ;; *) more+=(--continue) ;; esac   # a later job, or a run that was cut off
elif compgen -G "$twin/output/snapshot_*.hdf5" > /dev/null; then
    case " $* " in *" --continue "*) ;; *) more+=(--continue) ;; esac   # (cut off before its first restart file: from its last snapshot)
elif [ -f "$twin/ics/ics.hdf5" ]; then
    more+=(--reuse-ics)
fi
"$REPO/lamina" twin "$twin" --code pm "$@" --monofonic "$TOOLS/bin/monofonIC" ${more[@]+"${more[@]}"}
rc=$?
# shellcheck disable=SC1091
[ "$rc" -eq 75 ] && . "$REPO/scripts/cluster/next_job.sh" && next_job "$0" "$twin" "$@"
exit "$rc"
