# Selected pretrained and fine-tuned checkpoints

这12份文件是与论文两行预训练结果及最终Excel对应的实际模型。原件保留在实验目录；服务器本目录中的副本均已核对SHA256，但本次Git发布不含这些模型文件。分类和回归使用不同预训练来源。
These 12 model files are retained locally and excluded from this Git release; only this README and the model identity/hash records are published. File contents are unchanged from the original experiments. Classification and regression use separate pretraining sources.

| Task | Role | File | Original fold | Epoch |
|---|---|---|---|---|
| Classification | Pretraining | pretraining/classification_pre50.pt | — | 50 |
| Regression | Pretraining | pretraining/regression_pre10.pt | — | 10 |
| classification | Fine-tuned | classification/fold0_best_auc.pth | 1 | 242 |
| classification | Fine-tuned | classification/fold1_best_auc.pth | 2 | 191 |
| classification | Fine-tuned | classification/fold2_best_auc.pth | 3 | 180 |
| classification | Fine-tuned | classification/fold3_best_auc.pth | 4 | 158 |
| classification | Fine-tuned | classification/fold4_best_auc.pth | 5 | 172 |
| regression | Fine-tuned | regression/fold0_best_rmse.pth | 1 | 109 |
| regression | Fine-tuned | regression/fold1_best_rmse.pth | 2 | 110 |
| regression | Fine-tuned | regression/fold2_best_rmse.pth | 3 | 23 |
| regression | Fine-tuned | regression/fold3_best_rmse.pth | 4 | 26 |
| regression | Fine-tuned | regression/fold4_best_rmse.pth | 5 | 16 |

`fold0`–`fold4` correspond to original F1–F5. Classification uses no padding mask and evaluation batch32. Regression uses padding masks, evaluation batch4 and the saved training-fold target transform.

All-test-set inference (2900 classification / 514 regression rows) reproduced all eight paper means and 95% CIs at three decimals. See [metric comparison](../results/paper_excel_reinference_comparison.csv).

Model SHA256 and sizes: [manifest](../results/metadata/release_weights.json). Final Excel/CSV tables: [predictions](../results/predictions/). Inference uses `--checkpoint-dir checkpoints` and the existing ESM layer33 feature index.
