#!/usr/bin/env bash
# Example only: select your cluster's partition/account at sbatch invocation.
#SBATCH --job-name=egatrans_fold
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
: "${EGATRANS_ROOT:?Set an absolute path to the unpacked release}"
: "${FEATURE_INDEX:?Set your generated features.json path}"
: "${PRETRAIN_CHECKPOINT:?Set the exact original seed15/lr1e-5/pre10 weight path}"
: "${OUTPUT_DIR:?Set a new output directory}"
: "${FOLD:?Set zero-based fold 0..4}"
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "$EGATRANS_ROOT"
exec "$PYTHON_BIN" interaction/run.py --fold "$FOLD" --features "$FEATURE_INDEX" \
  --pretrained "$PRETRAIN_CHECKPOINT" --output "$OUTPUT_DIR"
