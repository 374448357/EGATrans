# Final pretrained-model predictions

[中文](README_ZH.md)

`predictions/` contains the final classification and regression workbooks and matching CSV files. Classification uses albumin-subset seed15/pre50 (2900 rows). Regression uses full-data seed15/LR1e-5/pre10 (514 rows); the workbook also retains 79 excluded records on a separate sheet.

Both pretraining checkpoints and all ten fine-tuned models are retained locally and excluded from this Git release. Their identities and hashes are included in `metadata/`. The workbooks, model epochs and predictions have been checked against full inference from those weights; all eight means and confidence intervals match the two pretrained paper rows at three decimals. See `PRETRAINED_FULL_VERIFICATION_ZH.md` and `paper_excel_reinference_comparison.csv`.

`metadata/` contains checkpoint hashes, original jobs/configurations, regression target transforms and the full-inference audit. The task-module CSV files are byte-identical to the matching CSVs in `predictions/`. No prediction or label was changed during this packaging step.

`metadata/workbook_build.json` is the historical pre10 workbook-generation record; use `metadata/full_reinference_audit.json` and `paper_excel_reinference_comparison.csv` for the current final-model results. Historical source records are retained, with replacements explicitly listed in `../provenance/release_updates.json`.
