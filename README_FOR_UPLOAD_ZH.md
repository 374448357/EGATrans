# 本次 GitHub 发布范围

本次发布代码、环境依赖、说明文档、下游数据及划分、已有预测Excel/CSV、MCTS代码及历史输出、MD参数和数值汇总，以及模型身份与哈希记录。

**不提交任何模型权重二进制文件。** 2份预训练和10份下游微调权重继续保留在服务器；`.gitignore`排除这些文件以及其他模型、embedding缓存、轨迹和本地压缩包。`checkpoints/`在Git中只保留README。

| 最终结果 | 文件 | 行数 |
|---|---|---:|
| 分类 | `results/predictions/classification_predictions.xlsx`、同名CSV | 2900 |
| 回归 | `results/predictions/regression_predictions.xlsx`、同名CSV | 514；Excel另含79条排除记录 |

模型身份、epoch和SHA256见`results/metadata/release_weights.json`及`configs/checkpoints.json`。分类使用albumin-subset pre50，回归使用full-data pre10。此前全量重新推理核对的是服务器本地权重；本次发布没有重新训练或修改模型。

`ASSET_MANIFEST.json`与`UPLOAD_MANIFEST.json`记录本次代码/数据文件，均不包含权重。旧的`upload/`压缩包含本地权重，不提交Git，不能用作本次Git发布内容的清单。

当前通用表格统计入口保留历史输入；最终两行预测以`results/predictions/`为准。`plotting/`中的历史论文绘图脚本仍需外部输入；可用仓库内数据运行`analysis/reproduce.py`核对最终指标并生成预测/MD数值图。ESM、embedding、预训练输入、MCTS历史模型及完整MD模拟资源另行配置。本次没有加入仓库外准备的305母体计算数据包。
