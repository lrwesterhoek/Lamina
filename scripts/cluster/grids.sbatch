#!/bin/bash -l
# PS-DTFE grids of a DMO run's (or a zoom's) snapshots on a Slurm cluster, with the options the run wrote (dmo.json).
#
#   sbatch scripts/cluster/grids.sbatch <run folder> [PS-DTFE options]
#   e.g. sbatch -p regular scripts/cluster/grids.sbatch /scratch/$USER/dmo624 -g 1024 -f density_a velocity_a
#
# One grid set per output/snapshot_NNN.hdf5, into <run>/snapdir_NNN/ps_output.* ('lamina runs grids': where Explore and
# the tools find them, numbered as TNG's snapshot at that redshift); a snapshot whose grids are there is skipped
# (--force remakes them). PS-DTFE takes the job's CPUs and memory itself and runs in its performance mode
# inside a batch job. For other data, './lamina run ps' and './lamina run pipeline' work in a job the same way.
# Set LAMINA_REPO (default ~/Lamina).
#SBATCH --job-name=lamina-grids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=300G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.log
set -uo pipefail

folder="${1:?give the run folder, then the PS-DTFE options}"
shift
REPO="${LAMINA_REPO:-$HOME/Lamina}"
# shellcheck disable=SC1091
. "$REPO/scripts/cluster/env.sh" || exit 1
"$REPO/lamina" resources
exec "$REPO/lamina" runs grids "$folder" "$@"
