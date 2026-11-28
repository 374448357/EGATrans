# EG-ATrans

[English](README.md) · [资源与待补项](docs/AVAILABILITY_ZH.md) · [字段说明](docs/DATA_SCHEMA_ZH.md) · [代码位置](docs/SOURCES_ZH.md)

蛋白–适配体相互作用分类及亲和力回归。主流程：**数据准备 → 特征计算 → 预训练 → 下游微调 → 预测 → 指标统计**。保留既有模型、划分、标签和训练算法。

当前待发布权重按任务区分：**分类为白蛋白子集 seed15/pre50；回归为全数据 seed15/LR1e-5/pre10**。两者不是同一份预训练模型。分类2900条、回归514条预测对应 revised 的两行预训练结果。见 [模型与论文核对](results/REVISED_MODEL_AUDIT.md)。原 No-PT 清单及 analysis/tables 保留为历史实验，不能用作新版主表同配方对照。
当前分类参考权重使用 `--pretrained checkpoints/pretraining/classification_pre50.pt`；回归使用 `--pretrained checkpoints/pretraining/regression_pre10.pt`。下列全数据预训练流程产生新的 pre10 实验，不复现分类白蛋白子集 pre50 的预训练。推理 `--checkpoint-dir checkpoints` 会按任务加载配置（分类不加 padding mask，回归加 mask）。


## 安装与资源

建议独立Python3.12环境，完整步骤见[环境与路径](docs/SETUP_ZH.md)。已有环境时：

```bash
python -m pip install -r requirements-model.txt -c constraints-tested.txt
# 仅统计已有预测：
python -m pip install -r requirements-analysis.txt
```

已提供environment.yml、主要包版本约束及check_environment.py；约束记录实测环境，不代表完整锁定或全新安装验证。训练需独占一张CUDA卡且至少20GiB空闲显存。脚本使用环境变量`PYTHON`，未设置时使用`python`；不分配GPU、不提交作业、不自动下载或启动前序阶段。

库内已有下游原始/划分表、预测、配置、checkpoint标识和主表统计输入。本次Git发布不包含模型权重二进制文件；保留2份预训练及10份微调模型的身份与SHA256记录，涉及`checkpoints/`的命令需先另行准备权重；最终Excel/CSV统一在`results/predictions/`。见[上传文件说明](README_FOR_UPLOAD_ZH.md)。具体预训练记录、ESM模型及embedding仍需按原流程另行配置。详见[资源说明](docs/AVAILABILITY_ZH.md)。

## 关键命令

从仓库根目录运行；以下变量须设为自己的路径，输出使用新目录/文件。各入口支持`--help`。

**1．数据准备。** 下游直接使用`interaction/data/splits/`和`Affinity/data/splits/`，不重新划分。AptaDB原始记录、已有标签、fold和预测的关联表已经在`Affinity/results/aptadb_values_with_egatrans_predictions.csv`，5条原始映射歧义/缺失保留标记。需要重新连接已有表时：

```bash
bash scripts/prepare.sh aptadb --output "$OUT/aptadb"
```

预训练准备仅读取外部提供的原始突变表、既存结构/能量结果、原始基准排除记录：

```bash
bash scripts/prepare.sh pretraining --source "$MUTATION_CSV" \
  --chai-root "$CHAI_ROOT" --benchmark-records "$BENCHMARK_RECORDS" --output "$OUT/prepared"
```

所需字段及文件树见[预训练说明](pretrain_data/README_ZH.md)。沿用原处理算法，不重新设计标签或生成结构/能量。

**2．特征。** 使用ESM2 t36/3B、第33层、2560维；提取器截断到最多1022残基，网络位置编码上限1700并非提取长度；模型及contact-regression配套文件须另外获取。RNA在输入适配器内编码，不需外部embedding文件。

```bash
bash scripts/features.sh --model "$ESM_MODEL" --output "$OUT/downstream_features" --device cuda
bash scripts/features.sh --model "$ESM_MODEL" --proteins "$OUT/prepared/proteins.csv" \
  --output "$OUT/pretraining_features" --device cuda
```

**3．预训练。** 固定seed15、峰值1e-5、原300epoch调度与30epoch warmup，实际运行20epoch，每轮保存、每10轮完整内部评估。

```bash
bash scripts/pretrain.sh --inputs "$OUT/prepared/inputs" \
  --features "$OUT/pretraining_features/features.json" --output "$OUT/pretrain"
```

上述全数据配方对应回归参考：下游接`epoch_0010.pt`，预训练不mask、下游mask。分类参考另行加载白蛋白子集`pre50`权重，下游也不mask；上述全数据流程不生成它。

**4．下游训练。** `fold 0–4`对应原F1–F5，每折独立运行、共用同一预训练来源。分类保留Adam1e-4与原采样/增强/BCE；回归保留AdamW1e-4、有效batch32/micro4和原Mixup损失。两者均300epoch、warmup/余弦，参数见`configs/downstream.json`。

```bash
bash scripts/train.sh classification --fold 0 --features "$OUT/downstream_features/features.json" \
  --pretrained checkpoints/pretraining/classification_pre50.pt --output "$OUT/classification_f0"
bash scripts/train.sh regression --fold 0 --features "$OUT/downstream_features/features.json" \
  --pretraining-run "$OUT/pretrain" --output "$OUT/regression_f0"
```

使用历史固定权重时改为`--pretrained "$PRETRAINED"`，检查固定SHA256；从零训练时两种预训练参数都不传。严格加载主干，丢弃两个能量头，重新初始化任务头。新运行不自动等同于历史论文结果。

**5．预测。** 加载完整已训练模型及其任务头，在固定测试划分上推理；可选新训练目录或外部参考权重目录：

```bash
bash scripts/predict.sh classification --fold 0 --run-dir "$OUT/classification_f0" \
  --features "$OUT/downstream_features/features.json" --output "$OUT/classification_f0.csv" --device cuda
bash scripts/predict.sh regression --fold 0 --checkpoint-dir "$FITTED_WEIGHTS" --profile pretrained \
  --features "$OUT/downstream_features/features.json" --output "$OUT/regression_f0.csv" --device cuda
```

Full/No-PT模型名称、epoch、hash分别见`configs/checkpoints.json`和`configs/checkpoints_no_pt.json`。No-PT用`--profile scratch`并指向单独权重根目录。保留原字段，分类输出概率与固定0.5阈值标签；回归恢复训练折保存的目标尺度。导出的fold从0开始。此入口用于已发表测试划分，不是任意新序列筛选接口。

**6．统计。** 不需要权重；仅在明确调用时计算，不绘图、不启动MD：

```bash
bash scripts/evaluate.sh predictions --task classification \
  --predictions results/predictions/classification_predictions.csv --output "$OUT/classification_metrics"
bash scripts/evaluate.sh predictions --task regression \
  --predictions results/predictions/regression_predictions.csv --output "$OUT/regression_metrics"
bash scripts/evaluate.sh tables --output "$OUT/tables12"
```

predictions也支持多个逐折CSV，五折齐全才输出均值±样本SD。tables复用85份已有逐折预测、5000次配对蛋白簇bootstrap、五折等权及百分位95%CI；详细口径见[统计说明](analysis/tables/README_ZH.md)，旧统计结果原样置于`analysis/tables/reference/`，本次没有重算。

## MCTS 候选搜索

已补入独立的[MCTS模块](MCTS/README_ZH.md)：搜索、历史模型、输入编码、layer36特征生成入口、4个蛋白的初始候选和历史结果，以及源代码/hash溯源。它使用历史layer36筛选权重，不混用上述layer33主流程。

```bash
bash scripts/mcts.sh --protein-id CD4 --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$MCTS_EMBEDDINGS/CD4.pt" --output "$OUT/mcts_cd4" --dry-run
```

去掉`--dry-run`才执行搜索，默认CPU；正式运行选择`--device cuda`。新输出记录输入hash和参数，历史结果未被覆盖或认定为已重现。核心流程不新增SELEX或消融实验运行模块。

上游CIF转换和FoldX RNAScan另有[可配置路径入口](pretrain_data/structure_tools/README_ZH.md)，原始历史脚本保留归档用途。

## 结果解释

源码`runtime/core/train.py`确认：全程300epoch按最高测试AUC/最低测试RMSE选模，严格改善才更新，并列保留最早；同一行指标来自同一checkpoint。最终轮和训练loss选模另存。测试选模、反复困难折探索偏倚仍在；SD不是95%CI，固定模型bootstrap不包含重训波动，也不消除选模偏倚。

预训练实现为ipTM加权的广义回归误差，不是原始分类GCE。AptaDB原始测量含义、文稿公式对应、资源归档等待补项见资源说明。新增MCTS的验证范围见[检查记录](checks/README.md)；没有执行完整搜索、训练或端到端科学复现。


## 绘图代码

[Fig.2 回归](plotting/fig2_regression.py)、[Fig.3 消融](plotting/fig3_ablation.py)、[Fig.4 SELEX](plotting/fig4_selex.py)、[Fig.5 MD](plotting/fig5_md.py)。这些是保留历史文件名的绘图脚本，文件名图号可能与修订稿不同。输入指向原服务器实验目录，完整的稿件绘图输入未随本次Git发布提供；运行前需在文件顶部配置路径并准备相应数据。图片输出到plotting/generated/fig2至fig5。仅使用仓库内最终预测和MD数值汇总的指标核对与绘图，可运行`python analysis/reproduce.py --output "$OUT/reproduced"`。Fig.1为人工排版示意图。
