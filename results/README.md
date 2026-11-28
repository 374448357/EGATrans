# Final predictions

[中文](README_ZH.md)

`predictions/` contains the final classification (2,900 rows) and regression (514 rows) CSV/Excel files. The regression workbook also lists 79 excluded records. `revised_pretrained_metrics.csv` contains the reported means and confidence intervals; `paper_excel_reinference_comparison.csv` compares those values with the saved verification results.

`metadata/` retains only the checkpoint/metric map, task-specific pretraining identities, model hashes; regression target transforms live in `Affinity/data/target_transforms/`. Model binaries are excluded from Git. Classification uses albumin-subset pre50; regression uses full-data pre10. The files are not interchangeable.
