# Pretraining

[中文](README_ZH.md) · [Main commands](../README.md)

`prepare.py` is the existing full-source `build_data.py` with explicit input/output paths and a handoff to the existing feature extractor. `labels.py` is the original strict Raw/Dif parser. Scientific operations are retained: matched mutant/WT pairs; same-parent/sequence averaging; per-parent min–max targets `y_E` and `y_delta`; recorded ipTM weights; exact downstream-pair exclusion; connected-parent grouped split (seed3). No structures, energy scans or new experimental labels are synthesized.

External preparation inputs:

| Argument | Required contents |
|---|---|
| `--source` | Original `muta_data_1700.csv`, 448928 rows; `TargetID`, `Apta_index`, `Protein_seq`, `inplaced_Sequence`, `inplaced_energy` |
| `--benchmark-records` | Original `classification_records.csv` and `regression_records.csv`, each with `Protein_seq`, `Sequence`; these define the exact-pair exclusion universe, not a substitute concatenation of arbitrary folds |
| `--chai-root` | `chai1_in/{Apta_index}_{TargetID}` FASTA (protein then RNA); `outputs/{Apta_index}_{TargetID}/0/pred.pdb`, `Raw_0_pred.model_idx_0.fxout`, `Dif_0_pred.model_idx_0.fxout`; `outputs/{Apta_index}_{TargetID}/scores.model_idx_0.npz` containing `iptm` |

The preparation entry refuses missing/ambiguous mappings. Outputs: `inputs/pretraining_train.csv`, `pretraining_validation.csv`, `normalization.csv`, paired/excluded evidence, `data_audit.json`, `DATA_READY`, and `proteins.csv` for `embedding/compute.py`. These concrete records are **not released**. The structure utilities are archived separately under `structure_tools/`; a complete portable raw-sequence → Chai/FoldX generation recipe and redistribution permissions are not established by this adapter.

`run.py` reads prepared tables and an external `features.json`. Required training fields: `Sequence`, `embedding_key`, `y_delta`, `y_E`, `weight`. Fixed counts:270681 train/67100 internal validation. `pretrain_data/config.json` controls the released seed15/LR1e-5 recipe:20 executed epochs,300-epoch schedule,30-epoch warmup, effective32/micro4, save every epoch, evaluate every10. Historical descriptive fields about old seed lists/save schedules are retained for provenance; `pretraining` and `execution` are the active configuration sections.

Outputs include model/optimizer/scheduler/RNG checkpoints, `ready_*.json`, `history.jsonl`, internal evaluations, config and initialization records. `--pretraining-run` in downstream training verifies the complete epoch10/config/history/hash; `--pretrained` instead requires the historical reference hash. Both use the same transfer function.

The loss is per-example `[(1 + squared_error)^0.7 - 1]/0.7`, then ipTM weighting and averaging over samples and both heads. Saved energy targets are relative structural-energy proxies, not measured binding affinities. Historical pretraining padding/pooling is retained. Do not interpret completion or decreasing loss as proof of transfer benefit.
