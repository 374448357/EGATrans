# Revised 稿件模型与预测对应核查

2026-11-27。以用户在当前会话提供的 revised 两张表为准。未修改论文，未发布 GitHub，未删除或改写原实验模型。

## 已更新的发布内容

分类：白蛋白子集 seed15/pre50，预训练 SHA256 `87d799740037af4c926c6e03f0317c4dbe7765c9e55221953958b7356083af0f`。F1–F5 为 280935/281128/281129/281130/281131，epoch 242/191/180/158/172。2900 条保存预测按 original_row_index、序列、蛋白、标签、fold 对齐后更新 CSV 与 Excel。保留历史不加 padding mask 的推理行为及 batch32。

回归：保留全数据 seed15/LR1e-5/pre10，预训练 SHA256 `dee8228bd3b88f32cc6b9c49a634f7f15b09753271aad18db608c6f643e2adab`。五折仍为 289596/289362/289363/289597/289598，epoch 109/110/23/26/16。514 条预测保持原值，79 条未纳入记录仍单独保留。回归保持 padding mask 及 evaluation batch4。

两份预训练及十份下游权重共 12 个，557,916,362 字节，已实际复制到服务器仓库 `checkpoints/`（这12份最终文件在2026-11-28的Git发布中排除，服务器副本保留）。详细路径、大小与 SHA256 见 `metadata/release_weights.json`。分类/回归身份配置见 `metadata/pretraining_profiles.json`。旧仓库文件在原仓库外有完整备份，实验源文件不变。

## 逐样本复算结果

复算全部保存预测的各折指标，并用既有 5000 次精确蛋白序列簇抽样复算五折等权均值的百分位 95% CI。并非合并 OOF 指标，也不是折间 SD。全部八项指标及 CI 在三位小数下均与用户提供的两行预训练结果一致。

| 任务 | 指标 | 复算均值 [95% CI] |
|---|---|---|
| 分类 pre50 | AUC | 0.905 [0.879, 0.927] |
| 分类 pre50 | ACC | 0.871 [0.853, 0.888] |
| 分类 pre50 | F1 | 0.757 [0.717, 0.792] |
| 分类 pre50 | MCC | 0.673 [0.622, 0.719] |
| 回归 pre10 | RMSE | 0.903 [0.749, 1.052] |
| 回归 pre10 | MAE | 0.597 [0.518, 0.687] |
| 回归 pre10 | Pearson | 0.696 [0.583, 0.785] |
| 回归 pre10 | C-index | 0.758 [0.713, 0.797] |

精确值见 `revised_pretrained_metrics.csv`。本轮没有重训；推理抽查的范围和误差见 `metadata/inference_smoke_check.json`，不将批次抽查称为全量重推理。

## 不能据此认定整张论文表都一致

1. **AptaTrans 含预训练分类行存在模型身份错配。** 用户表中 0.898/0.868/0.734/0.647 及全部 CI，逐项对应已归档的“原全数据 seed15 1e-4/pre10”EG-ATrans 结果。来源为 `classification_all_models_ci_20261105/results.json`，group `s15_lr1e4_p10`，作业 288570、288792–288795。仓库原 AptaTrans+PT 记录为 AUC 0.868、ACC 0.844、F1 0.698、MCC 0.595；不能将另一种结构的数值换成 AptaTrans 标签。本轮不代作者修改论文。
2. **新版 EG-ATrans 无预训练行有来源，但不是仓库原 No-PT 配方。** 分类 0.884/0.856/0.710/0.614，回归 1.017/0.669/0.646/0.746，均与 `egatrans_apta_reg_cv_20261126/CLASSIFICATION_REGRESSION_SCRATCH_RESULTS_ZH.md` 的五折结果及 CI 一致。它们采用 AptaTrans 式 200 轮、seed1004、batch8、固定 AdamW1e-5；本次选定预训练行采用 300 轮、seed42 的原下游配方。差异不能只归因于能量预训练。原 No-PT checkpoint 清单及 analysis/tables 仍标为历史记录，没有擅自换掉对照或消融。
3. **分类 pre50 与回归 pre10 的数据范围、损失和 padding 设置不同。** 分类 pre50 是旧白蛋白子集1057训练/295验证记录、ipTM 加权 MSE，不是全数据 q=0.7 广义回归误差预训练，也不是305个公开来源母体的完整能量包。`pretrain_data/run.py` 仍是全数据 pre10 配方，不能用它宣称重现 pre50 的预训练。
4. 其余分类基线以及其余回归学习模型的均值与 CI，与已归档 `table12_paired_ci_20261103/tables12_ci.csv` 在三位小数下一致。本轮重点复算两行发布模型，其余行是对既有归档统计的核对。
5. FoldX 的 Pearson 0.153、C-index 0.550 尚缺本次可确认的逐样本计算来源，不能把此行标为已复现。PPAI+SMOTE 回归不适用。
6. `analysis/tables`、原 No-PT 清单、历史绘图/消融数据保留原实验身份；它们不等同于新版主表。需要统一论文叙述和模型行名后，才能把整个仓库称为与 revised 全表一致。

测试 AUC/RMSE 选 checkpoint 的历史规则仍保留；固定模型 CI 不消除测试选模及多次探索偏倚。
