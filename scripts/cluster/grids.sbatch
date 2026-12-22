#!/bin/bash -l
# PS-DTFE grids of a twin's snapshots on a Slurm cluster, with the curved-cell flags the twin wrote (twin.json).
#
#   sbatch scripts/cluster/grids.sbatch <twin folder> [PS-DTFE options]
#   e.g. sbatch -p regular scripts/cluster/grids.sbatch /scratch/$USER/twin624 -g 1024 -f density_a velocity_a
#
# One grid set per output/snapshot_NNN.hdf5, into <twin>/grids/snapshot_NNN; a snapshot whose grids are there is
# skipped (delete them to remake). PS-DTFE takes the job's CPUs and memory itself and runs in its performance mode
# inside a batch job. For other data, './lamina run ps' and './lamina run pipeline' work in a job the same way.
# Set LAMINA_REPO (default ~/Lamina).
#SBATCH --job-name=lamina-grids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.log
set -uo pipefail

twin="${1:?give the twin folder, then the PS-DTFE options}"
shift
REPO="${LAMINA_REPO:-$HOME/Lamina}"
# shellcheck disable=SC1091
. "$REPO/scripts/cluster/env.sh" || exit 1
"$REPO/lamina" resources
cd "$twin" || exit 1
flags="$(sed -n 's/.*"ps_dtfe": *"\([^"]*\)".*/\1/p' twin.json)"
[ -n "$flags" ] || { echo "no PS-DTFE flags in $twin/twin.json"; exit 1; }
case " $flags " in *" --periodic "*) ;; *) flags="--periodic $flags" ;; esac   # (twins written before it was added)
mkdir -p grids
failed=0
for snap in output/snapshot_*.hdf5; do
    [ -e "$snap" ] || { echo "no snapshots in $twin/output"; exit 1; }
    name="$(basename "$snap" .hdf5)"
    if compgen -G "grids/$name*" >/dev/null; then
        echo "$name: grids there, skipped"
        continue
    fi
    # shellcheck disable=SC2086
    "$REPO/PS-DTFE" "$snap" "grids/$name" $flags "$@" || failed=$((failed + 1))
done
[ "$failed" -eq 0 ] || echo "$failed snapshot(s) failed"
exit "$failed"
