#!/bin/bash
# Step 02 on Nova: label every pixel use, fill or no_fill, then draw one check figure per year.
# Submit from the repository folder:  sbatch hpc/nova/02_pixel_status.sbatch
#SBATCH --job-name=smap02_status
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
python -u scripts/02_pixel_status.py

# One check figure per year of the period in study.yaml
years=$(python -c "from smapstack.config import load_config, period_years; print(*period_years(load_config().study))")
for year in $years; do
    python -u scripts/check_day_maps.py --year "$year"
done
echo "finished $(date)"