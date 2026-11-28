# Saved-prediction analysis

[中文](README_ZH.md)

Use `scripts/evaluate.sh predictions` for the existing four metrics and complete-five-fold mean/sample SD, or `scripts/evaluate.sh tables` for the archived Table1/2 paired protein-cluster bootstrap. Both support `--help`; both require a new output directory. See [table statistics](tables/README.md).

`reproduce.py` is the older combined metric/plot/MD-summary entry and is retained for provenance. It is not invoked by the main evaluation scripts. Plotting/SELEX/MD supplementary organization is separate from this main workflow.
