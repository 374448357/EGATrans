# Glue-code examples

[中文](README_ZH.md)

Use the six shell entries under `scripts/`, documented in the [main README](../README.md). `scripts/evaluate.sh predictions` calculates metrics only; `scripts/evaluate.sh tables` uses the fixed archived Table1/2 protocol. The older `egatrans_pipeline.py analysis` also plots and summarizes MD, and is not part of these main evaluation commands. No preceding training or extraction is implicitly launched.

For explicit training on a Slurm cluster, adapt `train_one_fold.sbatch` by supplying your partition/account and environment variables. One fold gets one job and one GPU. Nothing submits this example automatically. For regression replace only the task entry with `Affinity/run.py`. These examples do not alter scientific parameters or create data splits.
