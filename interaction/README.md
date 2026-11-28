# Interaction classification

[中文](README_ZH.md) · [Repository guide](../README.md)

This directory contains its own network (`model.py`), training loop (`training.py`), feature reader (`data.py`), losses, configuration and five-fold inputs. It does not import a central runtime or the other task. `run.py` and `predict.py` contain the actual training setup and inference loop.

From this directory, run:

```bash
python predict.py --fold 0 --features /path/to/features.json --checkpoint-dir /path/to/checkpoints --output /path/to/new_predictions.csv --device cpu
python run.py --fold 0 --features /path/to/features.json --pretrained /path/to/pretraining.pt --output /path/to/new_training_run
```

Replace the example paths with real files. From the repository root, use `python interaction/predict.py` or `python interaction/run.py` with the same arguments. `--help` lists all options. Folds 0–4 mean F1–F5. Checkpoint roots follow the filenames in `configs/checkpoints.json`; weights and ESM feature tensors are supplied separately. Training requires one CUDA GPU with at least 20 GiB free.

Prediction evaluates the selected fold's supplied test CSV. Choose `--run-dir` instead of `--checkpoint-dir` for a completed new training run. Omit pretraining options for scratch training; `--pretraining-run` accepts a complete epoch10 of the released full-data recipe. This is not the historical classification pre50 recipe.

The task directory can be copied separately and its training/prediction entries still run with the required Python dependencies and external inputs. The AptaDB table builder, where present, is a repository-wide table-joining utility. Helper files define reusable classes/functions and are not separate scientific tasks. Data hashes cover local split/config/target-transform files. The original test-selected 300-epoch procedure and its selection bias remain unchanged.
