# Code map

[中文](SOURCES_ZH.md)

| Function | Active code |
|---|---|
| Shared model, masking and task heads | `runtime/core/model.py`, `native_attention.py`, `diagnostic_model.py` |
| Downstream training and prediction | `runtime/fit.py`, `runtime/predict.py`; entry points in `interaction/` and `Affinity/` |
| Pretraining and energy labels | `pretrain_data/run.py`, `engine.py`, `resident.py`, `losses.py`, `prepare.py`, `labels.py` |
| Protein features | `embedding/compute.py` |
| AptaDB record/prediction join | `Affinity/build_review_table.py` |
| MCTS search and scorer | `MCTS/core.py`, `model.py`, `encoding.py`, `seed.py`, `run.py` |
| MD execution and saved numerical analysis | `MD/run.py`, `analysis/reproduce.py` |
| Command shortcuts | `scripts/` |
| Optional environment and behavior checks | `checks/` |

The MCTS implementation originates from the project's NAMatch screening workflow. Its historical scorer and layer36 features are distinct from the main layer33 workflow. Source and license headers remain in the active files. Duplicate historical source copies and packaging audit reports are retained outside the public file set.
