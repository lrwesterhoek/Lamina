#!/bin/bash -l
# A dark-matter-only (DMO) run evolved by lamina's own particle-mesh code (--code pm): one node, a few hours at most.
#
#   sbatch scripts/cluster/dmo_pm.sbatch <run folder> [lamina dmo options]
#   e.g. sbatch -p regular scripts/cluster/dmo_pm.sbatch /scratch/$USER/dmo624-pm --sim TNG300 --redshifts 0
#
# monofonIC makes the initial conditions (built by scripts/cluster/build.sh monofonic). A run that does not finish in
# the job's time stops with a restart file; 'lamina dmo' exits 75 and this script submits the next job, which goes on
# from it (LAMINA_DMO_MAX_JOBS, default 10, caps the chain). The 624^3 run of TNG300 takes 33 GB (the 3x mesh). It took
# 95 minutes on 10 Mac cores with the solver's first force; the present one is 4 times faster there. Set LAMINA_REPO
# (default ~/Lamina) and, if not ~/lamina-tools, LAMINA_TOOLS.
#SBATCH --job-name=lamina-dmo-pm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
set -uo pipefail

folder="${1:?give the run folder, then the lamina dmo options}"
shift
REPO="${LAMINA_REPO:-$HOME/Lamina}"
TOOLS="${LAMINA_TOOLS:-$HOME/lamina-tools}"
# shellcheck disable=SC1091
. "$REPO/scripts/cluster/env.sh" || exit 1
"$REPO/lamina" resources
more=()
if [ -f "$folder/pm/restart.hdf5" ]; then
    case " $* " in *" --continue "*) ;; *) more+=(--continue) ;; esac   # a later job, or a run that was cut off
elif compgen -G "$folder/output/snapshot_*.hdf5" > /dev/null; then
    case " $* " in *" --continue "*) ;; *) more+=(--continue) ;; esac   # (cut off before its first restart file: from its last snapshot)
elif [ -f "$folder/ics/ics.hdf5" ]; then
    more+=(--reuse-ics)
fi
"$REPO/lamina" dmo "$folder" --code pm "$@" --monofonic "$TOOLS/bin/monofonIC" ${more[@]+"${more[@]}"}
rc=$?
# shellcheck disable=SC1091
[ "$rc" -eq 75 ] && . "$REPO/scripts/cluster/next_job.sh" && next_job "$0" "$folder" "$@"
exit "$rc"
