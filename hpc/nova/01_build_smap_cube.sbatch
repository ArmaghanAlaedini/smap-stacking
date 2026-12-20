#!/bin/bash
# Step 01 on Nova: build the yearly SMAP cubes by local date, every year of the period.
# Submit from the repository folder:  sbatch hpc/nova/01_build_smap_cube.sbatch
#SBATCH --job-name=smap01_cube
#SBATCH --output=logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00

set -eo pipefail

# Software: the smapstack environment in /work
module load micromamba 2>/dev/null || true
export MAMBA_ROOT_PREFIX=/work/estherjo/alaedini/micromamba
eval "$(micromamba shell hook --shell=bash)"
micromamba activate smapstack

cd "$SLURM_SUBMIT_DIR"
echo "started $(date) on $(hostname), commit $(git rev-parse --short HEAD)"
python -u scripts/01_build_smap_cube.py
echo "finished $(date)"