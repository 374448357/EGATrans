# 所需资源

[English](AVAILABILITY.md)

| 资源 | 位置或要求 |
|---|---|
| 下游记录及五折划分 | `interaction/data/`、`Affinity/data/`，已包含。 |
| AptaDB来源快照和映射 | `Affinity/data/aptadb/`；记录与预测关联表在`Affinity/results/`。5条原始映射歧义/未解析记录仍保留标记。 |
| 最终预测及报告指标 | `results/predictions/`和`results/revised_pretrained_metrics.csv`。 |
| 蛋白特征 | 从[ESM](https://github.com/facebookresearch/esm)准备t36/3B模型及contact-regression配套文件，运行`embedding/compute.py`。Git中没有特征张量。 |
| 参考模型权重 | 未上传。文件名、epoch和SHA256见`Affinity/configs/`、`interaction/configs/`及`results/metadata/`，尚无公共下载地址。 |
| 预训练数据 | 另行准备突变记录、Chai结构/置信度、FoldX Raw/Dif，字段见`pretrain_data/README_ZH.md`。单独整理的305母体数据包未包含在此仓库。 |
| MCTS | 已包含初始候选和历史结果表；历史layer36权重和特征需按`MCTS/config.json`另行准备。 |
| MD | 已包含参数和保存的数值输出；完整体系、力场、轨迹及模拟工具需另外准备。 |
| 历史对照表 | `analysis/tables/inputs/`及统计代码，不等于完整修订稿对照表。 |
| 论文绘图 | 已有脚本，仍需稿件对应的外部输入。 |

复算已有预测不需要权重；新推理、训练、搜索及完整模拟需要上述资源。原始代码来源和许可头保留，未另行授予第三方代码或数据库记录的新许可。
