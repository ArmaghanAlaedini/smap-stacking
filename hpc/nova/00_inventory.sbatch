#!/bin/bash
# Step 00 on Nova: check the raw SMAP files of the study period.
# Submit from the repository folder:  sbatch hpc/nova/00_inventory.sbatch
#SBATCH --job-name=smap00_inventory
#SBATCH --output=logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00

set -eo pipefail

# Software: the smapstack environment in /work
module load micromamba 2>/dev/null || true
export MAMBA_ROOT_PREFIX=/work/estherjo/alaedini/micromamba
eval "$(micromamba shell hook --shell=bash)"
micromamba activate smapstack

cd "$SLURM_SUBMIT_DIR"
echo "started $(date) on $(hostname), commit $(git rev-parse --short HEAD)"
python scripts/00_inventory_raw.py
echo "finished $(date)"