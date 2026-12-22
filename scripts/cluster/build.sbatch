#!/bin/bash -l
# Build Lamina's programs and monofonIC on a compute node, for the CPU the runs will use (-march=native).
#
#   scripts/cluster/build.sh fetch                      first, on a login node (downloads the sources)
#   sbatch -p regular scripts/cluster/build.sbatch      then this, on the partition you will run on
#
# Set LAMINA_REPO (default ~/Lamina) and, if not ~/lamina-tools, LAMINA_TOOLS.
#SBATCH --job-name=lamina-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
REPO="${LAMINA_REPO:-$HOME/Lamina}"
exec "$REPO/scripts/cluster/build.sh" all
