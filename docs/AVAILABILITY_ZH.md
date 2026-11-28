# 数据与模型路径

[English](AVAILABILITY.md) · [运行流程](../README_ZH.md)

- **下游数据：**分类记录和五折划分位于 `interaction/data/`，回归记录和划分位于 `Affinity/data/`；AptaDB 快照及记录映射位于 `Affinity/data/aptadb/`。
- **参考模型：**按 [checkpoints/README.md](../checkpoints/README.md) 放置。微调读取 `checkpoints/pretraining/` 中对应权重；参考模型预测使用 `--checkpoint-dir checkpoints`。
- **最终结果：**预测 CSV/Excel 位于 `results/predictions/`，报告指标位于 `results/revised_pretrained_metrics.csv`。
- **ESM 特征：**从 [ESM](https://github.com/facebookresearch/esm) 准备 t36/3B 模型及 contact-regression 配套文件，再运行 `embedding/compute.py`。生成的 `features.json` 与 `.pt` 文件保存在同一目录。
- **能量预训练：**`pretrain_data/prepare.py` 读取原始突变表、Chai 结构/置信度及 FoldX Raw/Dif 文件，目录要求见 [pretrain_data/README_ZH.md](../pretrain_data/README_ZH.md)。305 个母体配对的数据包是子集，不能替代该预训练方案所需的完整输入。
- **MCTS：**初始候选与历史结果表位于 `MCTS/`；筛选模型及第 36 层特征的使用方式见 [MCTS/README_ZH.md](../MCTS/README_ZH.md)。
- **MD：**参数与数值结果位于 `MD/`；按 [MD/README_ZH.md](../MD/README_ZH.md) 的目录布局准备最小化体系、拓扑、索引及力场。
- **绘图：**`analysis/reproduce.py` 读取仓库已有结果。`plotting/` 的四个论文脚本读取各自 `DATA_ROOT` 下列出的源文件，需要将对应数据放到该位置。

保留原始代码来源与许可头，未另行授予第三方代码或数据库记录的新许可。
