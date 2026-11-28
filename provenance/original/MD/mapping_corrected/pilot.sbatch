#!/bin/bash -l
#SBATCH --job-name=PB_fixed_pilot
#SBATCH --account=hemin
#SBATCH --partition=cpu_8480,INTEL_6430
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/pilot_%j.out
#SBATCH --error=logs/pilot_%j.err
set -euo pipefail
source /public/home/yangxing/miniforge3/etc/profile.d/conda.sh
conda activate gmx_mmpbsa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/postprocess/mapping_corrected
python -B "$ROOT/pilot.py"
