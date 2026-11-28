#!/bin/bash -l
#SBATCH --job-name=PB_map_check
#SBATCH --account=hemin
#SBATCH --partition=cpu_8480,INTEL_6430
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=1-15%15
#SBATCH --output=logs/prepare_%A_%a.out
#SBATCH --error=logs/prepare_%A_%a.err
set -euo pipefail
source /public/home/yangxing/miniforge3/etc/profile.d/conda.sh
conda activate gmx_mmpbsa
module load apps/gromacs/2025.1-4090
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/postprocess/mapping_corrected
python -B "$ROOT/prepare.py" "$SLURM_ARRAY_TASK_ID"
