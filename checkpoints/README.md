# Pretrained and fine-tuned models

The 12 reference models are included in the repository and downloaded by `git clone`, using this layout:

```text
checkpoints/
  pretraining/classification_pre50.pt
  pretraining/regression_pre10.pt
  classification/fold0_best_auc.pth ... fold4_best_auc.pth
  regression/fold0_best_rmse.pth ... fold4_best_rmse.pth
```

Classification and regression use different pretraining models; their weights are not interchangeable. `fold0`–`fold4` correspond to the original F1–F5.

For fine-tuning, pass the corresponding `pretraining/*.pt` file to `--pretrained`. For prediction with a reference fitted model, pass `--checkpoint-dir checkpoints` to `interaction/predict.py` or `Affinity/predict.py`. The full commands are in the [main README](../README.md).

Exact filenames, selected epochs and SHA256 values are recorded in each task's `configs/checkpoints.json` and `configs/pretraining_profile.json`. File sizes and source identities are in [release_weights.json](../results/metadata/release_weights.json); the final CSV/Excel predictions are in [results/predictions](../results/predictions/).
