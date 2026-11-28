#!/bin/bash -l
#SBATCH --job-name=PB_fixed_summary
#SBATCH --account=hemin
#SBATCH --partition=cpu_8480,INTEL_6430
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=logs/collect_%j.out
#SBATCH --error=logs/collect_%j.err
set -euo pipefail
source /public/home/yangxing/miniforge3/etc/profile.d/conda.sh
conda activate gmx_mmpbsa
ROOT=/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/postprocess/mapping_corrected
python -B "$ROOT/collect.py"
