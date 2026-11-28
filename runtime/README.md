# Shared runtime

[中文](README_ZH.md)

`core/` is a copied research implementation. Only the historical-support import in`model.py` is relocated; its diff is in`provenance/adaptations.json`. `bridge.py` supplies external feature paths/device I/O and file verification. `predict.py` loads a complete fitted model; `fit.py` calls the frozen downstream function with explicit workspace/parent paths. The scripts never inspect Slurm queues or submit jobs.

Use the task-specific wrappers documented in interaction/Affinity. Do not directly call the old`core/train.py` CLI: it retains historical helper paths and an **unrelated MSE pretraining function**, which is not the generalized-error recipe packaged under pretrain_data. The copied function is retained to preserve the original file, not presented as the reference pretraining procedure.

Training is CUDA-only as in the historical implementation. Inference supports CPU/CUDA through an I/O adapter. Hardware, library and regenerated-feature differences can cause numerical variation; validate against the supplied prediction CSVs.
