# 代码位置

[English](SOURCES.md)

| 功能 | 实际代码 |
|---|---|
| 共享模型、mask和任务头 | `runtime/core/model.py`、`native_attention.py`、`diagnostic_model.py` |
| 下游训练与推理 | `runtime/fit.py`、`runtime/predict.py`；入口在`interaction/`和`Affinity/` |
| 预训练与能量标签 | `pretrain_data/`中的run、engine、resident、losses、prepare和labels |
| 蛋白特征 | `embedding/compute.py` |
| AptaDB记录与预测关联 | `Affinity/build_review_table.py` |
| MCTS搜索及评分模型 | `MCTS/core.py`、`model.py`、`encoding.py`、`seed.py`、`run.py` |
| MD运行与已有数值分析 | `MD/run.py`、`analysis/reproduce.py` |
| 命令快捷入口 | `scripts/` |
| 可选的环境与行为检查 | `checks/` |

MCTS来自项目原有NAMatch筛选流程，其历史评分模型及layer36特征与主流程layer33模型不同。实际代码中的来源和许可头保留。历史源码副本和整理报告不再放入公开文件集合，服务器记录保留。
