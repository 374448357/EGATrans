# EG-ATrans

[中文](README_ZH.md) · [Required resources](docs/AVAILABILITY.md) · [Data columns](docs/DATA_SCHEMA.md) · [Workflow and hyperparameters (中文)](WORKFLOW_ZH.md)

Protein–aptamer classification, affinity regression, energy-guided pretraining and MCTS candidate search. Run the Python files directly from the repository root.

## Run with the included data

Use Python 3.12. These commands need no model weights or GPU:

```bash
python -m pip install -r requirements-analysis.txt
python analysis/metrics.py --task classification --predictions results/predictions/classification_predictions.csv --output generated/classification_metrics
python analysis/metrics.py --task regression --predictions results/predictions/regression_predictions.csv --output generated/regression_metrics
python analysis/reproduce.py --output generated/summary
```

The first two commands recalculate the five fold metrics and their mean/sample SD. The last also plots the saved predictions and summarizes the included MD numerical results. Sample SD is not a 95% confidence interval. Use new output directories when rerunning.

Final results: `results/predictions/` contains 2,900 classification and 514 regression predictions in CSV/Excel; the regression workbook also records 79 excluded entries. Reported means and confidence intervals are in `results/revised_pretrained_metrics.csv`.

## Train or make new predictions

```bash
python -m pip install -r requirements-model.txt -c constraints-tested.txt
python embedding/compute.py --model "$ESM_MODEL" --output generated/features --device cuda
python interaction/run.py --fold 0 --features generated/features/features.json --pretrained "$CLASSIFICATION_PRETRAINED" --output generated/classification_f0
python Affinity/run.py --fold 0 --features generated/features/features.json --pretrained "$REGRESSION_PRETRAINED" --output generated/regression_f0
python interaction/predict.py --fold 0 --checkpoint-dir "$FITTED_WEIGHTS" --features generated/features/features.json --output generated/classification_f0.csv --device cuda
python Affinity/predict.py --fold 0 --checkpoint-dir "$FITTED_WEIGHTS" --features generated/features/features.json --output generated/regression_f0.csv --device cuda
```

Set the quoted variables to real local paths. **Model weights and ESM features are not included in Git.** ESM extraction requires the ESM2 t36/3B model and its contact-regression companion; reference checkpoints must be supplied separately. Training requires one allocated CUDA GPU with at least 20 GiB free. Folds 0–4 correspond to original F1–F5. Omit `--pretrained` to start a new scratch run; new runs are not automatically reproductions of the reported models.

The reference classification model uses albumin-subset pre50 with ipTM-weighted MSE and no padding masks. Regression uses full-data pre10 with the generalized regression objective and downstream padding masks. Their weights are not interchangeable. The full-data pretraining entry does not recreate the historical classification pretraining. Model identities/hashes are retained in the task-local `configs/` folders and `results/metadata/`; regression target transforms are in `Affinity/data/target_transforms/`.

## Other Python entries

| Purpose | Entry |
|---|---|
| AptaDB records and predictions | `Affinity/build_review_table.py` |
| Energy labels and pretraining | `pretrain_data/prepare.py`, `pretrain_data/run.py` |
| CIF conversion and FoldX scan | `pretrain_data/structure_tools/run.py` |
| MCTS search | `MCTS/run.py` |
| MD execution | `MD/run.py` |
| Historical comparison-table bootstrap | `analysis/tables/run.py` |
| Manuscript plotting scripts | `plotting/` |

Each CLI supports `--help`. Additional inputs are described in the corresponding module README. The complete pretraining records, 305-parent computational-data package, MCTS historical weights and full MD resources are not included. `analysis/tables/` retains historical comparison inputs, not the complete revised paper table. The manuscript plotting scripts require their original external inputs.

## Code layout

`Affinity/` contains the complete affinity-regression implementation; `interaction/` contains the classification implementation. Each owns its `model.py`, `training.py`, `predict.py`, feature reader, losses and input configuration. `pretrain_data/` likewise owns its pretraining network and engine. There is no central runtime dependency or shell dispatcher. You can run each task from its directory or call its Python entry from the repository root.

The same network operations are retained in the task-local model files so a task can be copied independently. Helper modules are imported by the task entries. Model weights and protein features are still external inputs, not code.

The historical training rule selects the maximum test AUC/minimum test RMSE over 300 epochs. Saved-model confidence intervals do not remove this selection bias or include retraining uncertainty. See [resources](docs/AVAILABILITY.md) for the execution requirements and limits.
