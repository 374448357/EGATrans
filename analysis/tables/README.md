Historical table inputs (2026-11-03). These retain the old full-data pre10 classification and original-recipe No-PT, not the revised manuscript table. See ../../results/REVISED_MODEL_AUDIT.md for the current model correspondence.

# Table 1/2 statistics

[中文](README_ZH.md)

`run.py` is the archived `table12_paired_ci_20261103/statistics.py` with only a new output-directory CLI. Inputs, metric definitions, bootstrap and summary rules are unchanged. `inputs/` contains85 saved prediction files (classification9 methods ×5 folds; regression8 ×5). `input_inventory.json` maps method/fold to file hash, threshold, expected metrics and original run/checkpoint information when recorded. `source_table_snapshot.json` is the archived comparison target; `reference/` contains unchanged previously computed outputs. No models are executed here.

```bash
bash scripts/evaluate.sh tables --output "$OUT/tables12"
```

Protocol: equal mean over the five fold metrics; sample SD with `ddof=1`;5000 valid paired bootstrap resamples of exact protein-sequence clusters shared across folds/methods; fixed RNG seeds20261103/20261104;2.5/97.5 percentiles for95%CI. Undefined draws are rejected jointly and audited. Existing paired comparisons and auxiliary Bonferroni intervals for15 primary AUC/RMSE comparisons are retained. PPAI thresholds0.44, other archived methods as recorded; no threshold tuning. See preserved `PLAN_ZH.md` for the original protocol.

Outputs include per-fold metrics, means/SD/CIs, paired differences, alignment audits and bootstrap distributions. This is uncertainty conditional on fixed selected models/predictions, not repeated training or nested validation. It does not remove test-selection/exploration bias. FoldX's manuscript-only row lacks traceable per-sample predictions and is not given a fabricated CI. New predictions can use `scripts/evaluate.sh predictions`; the fixed Table1/2 input set is not silently replaced.
