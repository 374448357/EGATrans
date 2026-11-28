# EG-ATrans

[English](README.md) · [所需资源](docs/AVAILABILITY_ZH.md) · [数据字段](docs/DATA_SCHEMA_ZH.md) · [完整流程与超参数](WORKFLOW_ZH.md)

蛋白–适配体分类、亲和力回归、能量预训练及MCTS搜索。以下命令均从仓库根目录直接运行Python文件。

## 下载后直接复算已有结果

使用Python 3.12。这组命令不需要权重或GPU：

```bash
python -m pip install -r requirements-analysis.txt
python analysis/metrics.py --task classification --predictions results/predictions/classification_predictions.csv --output generated/classification_metrics
python analysis/metrics.py --task regression --predictions results/predictions/regression_predictions.csv --output generated/regression_metrics
python analysis/reproduce.py --output generated/summary
```

前两条分析命令计算五折指标及均值/样本标准差，最后一条还会绘制保存预测并汇总仓库内MD数值。样本标准差不是95%置信区间。重复执行时使用新的输出目录。

`results/predictions/`统一保存分类2900条、回归514条预测的CSV和Excel；回归Excel另含79条排除记录。报告的均值与置信区间见`results/revised_pretrained_metrics.csv`。

## 训练或生成新预测

```bash
python -m pip install -r requirements-model.txt -c constraints-tested.txt
python embedding/compute.py --model "$ESM_MODEL" --output generated/features --device cuda
python interaction/run.py --fold 0 --features generated/features/features.json --pretrained "$CLASSIFICATION_PRETRAINED" --output generated/classification_f0
python Affinity/run.py --fold 0 --features generated/features/features.json --pretrained "$REGRESSION_PRETRAINED" --output generated/regression_f0
python interaction/predict.py --fold 0 --checkpoint-dir "$FITTED_WEIGHTS" --features generated/features/features.json --output generated/classification_f0.csv --device cuda
python Affinity/predict.py --fold 0 --checkpoint-dir "$FITTED_WEIGHTS" --features generated/features/features.json --output generated/regression_f0.csv --device cuda
```

变量需设置为实际文件路径。**GitHub没有上传模型权重和ESM特征。** 特征计算需要另行准备ESM2 t36/3B及contact-regression配套文件；参考模型权重也需单独准备。训练需要一张已分配且至少有20 GiB空闲显存的CUDA卡。fold 0–4对应F1–F5；不传`--pretrained`可开始新的从零训练，不能自动视为已复现论文模型。

分类参考模型使用白蛋白子集pre50、ipTM加权MSE及不加padding mask的设置；回归使用全数据pre10、广义回归损失及下游padding mask。两套权重不能互换。全数据预训练入口不重建历史分类预训练。各任务的`configs/`目录和`results/metadata/`保留模型身份、哈希；回归目标还原参数在`Affinity/data/target_transforms/`。

## 其他入口

| 用途 | Python文件 |
|---|---|
| AptaDB记录关联 | `Affinity/build_review_table.py` |
| 能量标签与预训练 | `pretrain_data/prepare.py`、`pretrain_data/run.py` |
| CIF转换和FoldX扫描 | `pretrain_data/structure_tools/run.py` |
| MCTS搜索 | `MCTS/run.py` |
| MD运行 | `MD/run.py` |
| 历史对照表bootstrap统计 | `analysis/tables/run.py` |
| 论文绘图 | `plotting/`中的py文件 |

命令行入口支持`--help`，额外输入见各模块README。完整预训练记录、305母体计算数据包、MCTS历史权重和完整MD资源未包含在本次Git发布中。`analysis/tables/`是历史对照输入，并非整张修订稿主表；论文绘图脚本仍需其原始外部输入。

## 代码位置

`Affinity/`自行包含亲和力回归代码，`interaction/`自行包含分类代码；各自有`model.py`、`training.py`、`predict.py`、数据读取、损失函数和配置。`pretrain_data/`也自行包含预训练模型和训练引擎。已取消中央runtime和shell分发层，可以进入对应目录直接运行，或从仓库根目录调用Python入口。

相同的网络运算保留在各任务目录中，以支持独立复制和运行。辅助模块由任务入口调用。权重和蛋白特征属于另行提供的输入文件。

历史训练规则是在300轮中选择测试AUC最高/测试RMSE最低的模型。固定模型的置信区间不消除测试选模偏倚，也不包含重新训练的不确定性。运行所需资源见[资源说明](docs/AVAILABILITY_ZH.md)。
