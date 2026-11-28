# Classification

[中文](README_ZH.md) · [Main workflow](../README.md)

`data/` contains frozen raw tables and `splits/classification_train_1.csv` through fold5 with matching test files. CLI folds0–4 correspond to F1–F5. `run.py` calls the shared `runtime/fit.py` and archived downstream trainer; `predict.py` calls `runtime/predict.py` with strict whole-checkpoint loading.

```bash
bash scripts/train.sh classification --help
bash scripts/predict.sh classification --help
bash scripts/evaluate.sh predictions --help
```

Run commands from the repository root. Supply external feature/output paths; use either the pinned `--pretrained` checkpoint or a new `--pretraining-run`, or neither for scratch. Prediction uses `--checkpoint-dir` plus the Full/No-PT map, or a completed `--run-dir`. Existing predictions under `results/` are preserved. Data fields: [schema](../docs/DATA_SCHEMA.md); resources: [availability](../docs/AVAILABILITY.md).
