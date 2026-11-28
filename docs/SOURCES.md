# Source map

[中文](SOURCES_ZH.md)

| Purpose | Original location (read-only) | Release snapshot |
|---|---|---|
| Current downstream training | /public/home/yangxing/code/Aptamer_Affinity/review/gce_pre10_three_seed_cv_20261011/train.py | provenance/original/downstream/train.py |
| Current model, masking and shared helpers | /public/home/yangxing/code/Aptamer_Affinity/review/gce_pre10_three_seed_cv_20261011/ | provenance/original/downstream/ |
| Seed15 low-LR pretraining entry | /public/home/yangxing/code/Aptamer_Affinity/review/gce_seed15_lr_pre20_20261011/pretrain_run.py | provenance/original/pretraining/gce_seed15_lr_pre20_20261011/pretrain_run.py |
| Accelerated pretraining implementation | /public/home/yangxing/code/Aptamer_Affinity/review/attention_gce_speed_20261002/ | provenance/original/pretraining/attention_gce_speed_20261002/ |
| Input caching and pretraining model | /public/home/yangxing/code/Aptamer_Affinity/review/attention_gce_cached_20261002/ | provenance/original/pretraining/attention_gce_cached_20261002/ |
| Original feature extractor | /public/home/yangxing/code/Aptamer_Affinity/review/confidence_gce_pretraining_20260916/extract.py | provenance/original/embedding/extract.py |
| Original AptaDB collection/conversion | /public/home/yangxing/code/Aptamer_Affinity/Aptamer_Data/ | provenance/original/aptadb/ |
| Recorded MD repetitions | /public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/ | provenance/original/MD/ |
| Previously assembled public layout, not current result implementation | /public/home/yangxing/code/EGATrans/ | Previous worktree retained in external backup; now this GitHub-ready tree |


This GitHub working tree replaces the old public-layout contents after an external backup. The original result-producing research directories are unchanged. `provenance/remote_sources.json` and `local_sources.json` record source paths, SHA256 and byte sizes for every copied file. Original files are never executed by the collector. `provenance/original/` preserves bytes; active portable wrappers live separately. The10 downstream checkpoint hashes remain recorded; the weight files stay outside this Git repository.

Absolute paths in archived scripts/metadata are evidence of historical execution, not portable dependencies. The old EGATrans layout contains older architectures/settings and is not silently treated as the implementation that produced these results. `runtime/core/train.py` also contains an unrelated historical MSE pretraining function; only its downstream function is used by the task wrappers.

Portable changes: I/O paths and device selection, explicit checkpoint map and feature index, new CLI wrappers, CSV statistical/plot entry, MD shell-to-subprocess command wrapper. Model structure, learned tensors, labels, splits, scalar loss formulas, scheduling and selection rules remain as recorded. The original pretraining train/evaluate/setup function bodies and resident step/loss functions are independently checked for exact source equivalence.

MCTS sources: `NAMatch/experment/screen/mcts_screening.py`, `module/test_model.py`, `DataSet/data.py` and `utils.py`. Full files are byte-preserved under `provenance/original/mcts/`, recorded in `remote_sources.json`; active definitions are extracted to `MCTS/` and checked for AST equality by `checks/test_mcts.py`. Historical screening assets are not silently relabelled as the current main workflow or final paper version.
