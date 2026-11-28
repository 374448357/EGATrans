#!/bin/bash -l
#SBATCH --job-name=Apt_NPT3
#SBATCH --account=hemin
#SBATCH --partition=gpu4090_ada
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --array=1-15%6
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

set -euo pipefail
module load apps/gromacs/2025.1-4090
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export GMX_MAXBACKUP=-1
ROOT=/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104
PY=/public/home/yangxing/.conda/envs/cuda121/bin/python
eval "$($PY -B "$ROOT/manage.py" env "${SLURM_ARRAY_TASK_ID:?}")"
cd "$RUN/work"
stage() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$RUN/stages.log"
    printf '%s\n' "$*" > "$RUN/STATUS.txt"
}
trap 'rc=$?; stage "FAILED exit=$rc line=$LINENO"; exit "$rc"' ERR
if [[ -f "$RUN/DONE.json" ]]; then exit 0; fi
$PY -B "$ROOT/manage.py" verify "$SLURM_ARRAY_TASK_ID"
stage "START apt=$APT replicate=$REP seed=$SEED GPU=$CUDA_VISIBLE_DEVICES"
gmx --version > "$RUN/gromacs_version.txt" 2>&1
env | sort | grep -E '^(SLURM|CUDA_VISIBLE|OMP_)' > "$RUN/resource_environment.txt"
cp -n "$INPUT"/*.top "$INPUT"/*.itp "$INPUT"/*.ndx .
if [[ ! -e amber99sb-ildn.ff ]]; then ln -s "$INPUT/amber99sb-ildn.ff" .; fi
run_md() {
    local phase="$1"
    if [[ -s "$RUN/$phase/$phase.cpt" ]]; then
        gmx mdrun -deffnm "$RUN/$phase/$phase" -ntmpi 1 -ntomp "$OMP_NUM_THREADS" -pin on -cpt 5 \
            -cpi "$RUN/$phase/$phase.cpt" -append >> "$RUN/$phase/mdrun.stdout" 2>&1
    else
        gmx mdrun -deffnm "$RUN/$phase/$phase" -ntmpi 1 -ntomp "$OMP_NUM_THREADS" -pin on -cpt 5 \
            >> "$RUN/$phase/mdrun.stdout" 2>&1
    fi
    grep -q 'Finished mdrun' "$RUN/$phase/$phase.log"
    if grep -Eiq 'LINCS WARNING|Constraint error|Fatal error|Segmentation fault' "$RUN/$phase/$phase.log"; then
        stage "FAILED numerical warning in $phase"; return 1
    fi
    touch "$RUN/$phase/COMPLETED"
}
if [[ ! -e "$RUN/nvt/COMPLETED" ]]; then
    stage 'NVT 500 ps: original parameters, independent velocity seed'
    if [[ ! -e "$RUN/nvt/nvt.tpr" ]]; then
        gmx grompp -f "$RUN/mdp/nvt.mdp" -c "$INPUT/em.gro" -r "$INPUT/em.gro" \
            -p mole.top -n index.ndx -o "$RUN/nvt/nvt.tpr" \
            -po "$RUN/nvt/mdout.mdp" -pp "$RUN/nvt/processed.top" > "$RUN/nvt/grompp.log" 2>&1
    fi
    run_md nvt
fi
if [[ ! -e "$RUN/npt/COMPLETED" ]]; then
    stage 'NPT 2 ns: 310 K, 1 bar, isotropic C-rescale'
    if [[ ! -e "$RUN/npt/npt.tpr" ]]; then
        gmx grompp -f "$RUN/mdp/npt.mdp" -c "$RUN/nvt/nvt.gro" -t "$RUN/nvt/nvt.cpt" \
            -p mole.top -n index.ndx -o "$RUN/npt/npt.tpr" \
            -po "$RUN/npt/mdout.mdp" -pp "$RUN/npt/processed.top" > "$RUN/npt/grompp.log" 2>&1
    fi
    run_md npt
fi
if [[ ! -e "$RUN/md/COMPLETED" ]]; then
    stage 'PRODUCTION 100 ns NVT: byte-identical original md.mdp, start from NPT'
    if [[ ! -e "$RUN/md/md.tpr" ]]; then
        gmx grompp -f "$RUN/mdp/md.mdp" -c "$RUN/npt/npt.gro" -t "$RUN/npt/npt.cpt" \
            -p mole.top -n index.ndx -o "$RUN/md/md.tpr" \
            -po "$RUN/md/mdout.mdp" -pp "$RUN/md/processed.top" > "$RUN/md/grompp.log" 2>&1
    fi
    run_md md
fi
stage 'Saving NPT and production thermodynamic diagnostics'
printf 'Temperature\nPressure\nDensity\nVolume\n0\n' | gmx energy -f "$RUN/npt/npt.edr" \
    -o "$RUN/analysis/npt_thermodynamics.xvg" > "$RUN/analysis/npt_energy.log" 2>&1
printf 'Temperature\nPressure\nPotential\n0\n' | gmx energy -f "$RUN/md/md.edr" \
    -o "$RUN/analysis/md_thermodynamics.xvg" > "$RUN/analysis/md_energy.log" 2>&1
$PY -B "$ROOT/manage.py" finish "$SLURM_ARRAY_TASK_ID"
stage 'COMPLETED: all raw trajectory, energy, checkpoint and diagnostic files retained'
