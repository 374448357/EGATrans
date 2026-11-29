# EG-ATrans

[English](README.md)

EG-ATrans 用于蛋白–适配体相互作用分类和亲和力预测，并提供能量预训练、MCTS 候选搜索和分子动力学分析代码。

从头训练按第 1–7 节执行；已有微调模型时从第 1、3、6 节开始；只查看仓库已有结果，运行第 7、10 节即可。

以下命令在 Linux / VS Code Remote-SSH 的 Bash 终端、仓库根目录运行。将 `/data/...` 替换为自己的文件路径，重复运行时使用新的输出目录。

## 1. 安装

使用 Python 3.12、PyTorch 2.7.1。训练需要一张可见的 CUDA GPU，当前入口要求至少 20 GiB 空闲显存；预测支持 CPU。FoldX 和 GROMACS 2025.1 在需要结构计算时单独安装。

```bash
git clone https://github.com/374448357/EGATrans.git
cd EGATrans
conda create -n egatrans python=3.12 -y
conda activate egatrans
python -m pip install -r requirements-model.txt -c constraints-tested.txt
```

只做已有结果分析时，安装分析依赖即可：

```bash
python -m pip install -r requirements-analysis.txt
```

## 2. 数据处理与 FoldX

原始数据只保留 [AptaDB](data/aptadb.xlsx)（1,350 条亲和力记录）和 [Aptamer Base](data/aptamerbase.xlsx)（2,900 条基准记录）两份 Excel，文件内容保持原样。预测结果只保留 [AptaDB 回归](results/aptadb_predictions.xlsx)（514 条评估记录）与 [Aptamer Base 分类](results/aptamerbase_predictions.xlsx)（2,900 条）两份 Excel；回归工作簿另列研究中排除的 79 条记录，预测范围不等于原始 AptaDB 快照的全部记录。

已有分类数据位于 `interaction/data/splits/`，回归数据位于 `Affinity/data/splits/`。使用这些数据训练时，直接进入第 3 节。

[FoldX Excel](data/aptadb_foldx/energy_results.xlsx) 包含 305 个原始 AptaDB 蛋白质–适配体配对的 55,040 条扫描记录，其中 22 个配对也与 Aptamer Base 一致。全部 305 个来源匹配的配对均保留，不包含 1,095 个随机补充配对。[结构目录](data/aptadb_foldx/structures/) 每个配对只保留一份 Chai 0 号模型原始 CIF，共 305 个文件。`observation_id` 中冒号前的部分对应 CIF 文件名。这里保存的是母体模型，没有逐条扫描记录的独立结构。

Excel 保留记录中的序列和 FoldX 原始总能量，不包含能量差、归一化数据或训练标签。扫描中包含重复 WT 计算和不改变碱基的替换，因此每行是一条计算记录，不代表互不重复的突变体。

- `observation_id`：母体编号及从 0 开始的扫描记录序号。
- `TargetID`：蛋白靶标编号。
- `Apta_index`：适配体编号。
- `Protein_seq`：输入蛋白质序列。
- `original_sequence`：数据库原始适配体序列。
- `mutant_sequence`：映射到原始输入序列上的扫描序列标签。
- `Raw_mutant_total_energy`：FoldX Raw 输出中的突变体复合物总能量原值，单位 kcal/mol。
- `Raw_WT_total_energy`：同一输出中对应 WT 参考复合物的总能量原值，单位 kcal/mol。

保留的已知问题：179 个 DNA 配对在 Chai 输入中被标为 RNA，其 0 号模型原始 CIF 在 T 位置含有 `X`，保存的 FoldX WT 结构中缺少这些残基。此处保留全部 305 个配对及当时输出的能量；表中的序列标签不表示结构完整包含了原始序列的所有残基。

另有 5 个 SELEX 结构位于 [SELEX/structures/](SELEX/structures/)。

需要从结构计算能量时，从 `pretrain_data/structure_tools/run.py` 开始。先将已有的复合物 CIF 转成 PDB：

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input /data/complex.cif \
  --output generated/structure/complex.pdb
```

使用许可有效的 FoldX 程序运行 RNA 突变扫描：

```bash
python pretrain_data/structure_tools/run.py rna-scan \
  --input generated/structure/complex.pdb \
  --foldx /opt/foldx/foldx \
  --foldx-workdir /opt/foldx \
  --output generated/foldx_scan \
  --output-prefix 0
```

扫描结果保存在 `generated/foldx_scan/`。将匹配的原始突变记录、结构、FoldX Raw/Dif 结果和 ipTM 准备好后，用 `prepare.py` 整理预训练标签：

```bash
python pretrain_data/prepare.py \
  --source /data/pretraining/mutations.csv \
  --chai-root /data/pretraining/chai \
  --benchmark-records /data/pretraining/benchmark_records \
  --output generated/pretraining_data
```

训练/验证表输出至 `generated/pretraining_data/inputs/`，`proteins.csv` 接第 3 节。突变 CSV 需含 `TargetID`、`Apta_index`、`Protein_seq`、`inplaced_Sequence`、`inplaced_energy`。`--benchmark-records` 目录放 `classification_records.csv` 和 `regression_records.csv`。`--chai-root` 下的输入为 `chai1_in/{Apta_index}_{TargetID}`；每个 `outputs/{Apta_index}_{TargetID}/` 含 `scores.model_idx_0.npz` 及 `0/` 下的 `pred.pdb`、Raw、Dif 文件。本固定全数据方案要求 270,681 条训练标签和 67,100 条验证标签，公开的 FoldX Excel 不是该预处理训练输入。

## 3. 特征提取

入口为 `embedding/compute.py`，将蛋白序列转换为主模型使用的 ESM2 第 33 层特征。ESM 模型及同目录下的 `esm2_t36_3B_UR50D-contact-regression.pt` 需提前准备。

提取仓库已有下游数据的特征：

```bash
python embedding/compute.py \
  --model /data/esm/esm2_t36_3B_UR50D.pt \
  --proteins embedding/proteins.csv \
  --output generated/downstream_features \
  --device cuda
```

需要重新预训练时，再提取第 2 节生成的蛋白列表：

```bash
python embedding/compute.py \
  --model /data/esm/esm2_t36_3B_UR50D.pt \
  --proteins generated/pretraining_data/proteins.csv \
  --output generated/pretraining_features \
  --device cuda
```

后续命令的 `--features` 指向输出目录中的 `features.json`。索引与特征张量应放在一起。

## 4. 能量预训练

入口为 `pretrain_data/run.py`，读取准备好的能量标签和蛋白特征：

```bash
python pretrain_data/run.py \
  --inputs generated/pretraining_data/inputs \
  --features generated/pretraining_features/features.json \
  --output generated/pretraining_run
```

训练配置位于 `pretrain_data/config.json`，模型及训练记录保存到 `generated/pretraining_run/`。当前入口执行全数据预训练方案；新生成的第 10 轮权重可用于后续回归微调。分类参考模型使用历史子集权重 `checkpoints/pretraining/classification_pre50.pt`。

## 5. 下游微调

### 使用已有数据训练分类模型

入口为 `interaction/run.py`，读取 `interaction/data/splits/` 中对应折的数据：

```bash
for fold in 0 1 2 3 4; do
  python interaction/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained checkpoints/pretraining/classification_pre50.pt \
    --output "generated/training/classification_fold${fold}" || break
done
```

### 使用已有数据训练回归模型

入口为 `Affinity/run.py`，读取 `Affinity/data/splits/` 中对应折的数据：

```bash
for fold in 0 1 2 3 4; do
  python Affinity/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained checkpoints/pretraining/regression_pre10.pt \
    --output "generated/training/regression_fold${fold}" || break
done
```

如果使用第 4 节新训练的模型，将回归命令中的 `--pretrained ...` 换成 `--pretraining-run generated/pretraining_run`。省略预训练参数则从随机初始化的任务网络开始训练。

上述循环依次运行五折；只测试第一折时，将循环改为 `for fold in 0`。训练配置在各任务的 `configs/downstream.json`；选中的模型保存为 `test_selected_all_epoch_best.pt`。当前实现沿用历史测试指标选模规则。

### 使用自己的数据

仍从 `interaction/run.py` 或 `Affinity/run.py` 进入。在独立仓库副本中，按 已有划分格式准备并替换对应的 `data/splits/` 训练/测试 CSV，同步该任务 `data_manifest.json` 中被替换文件的 SHA256。用自己的蛋白列表运行第 3 节的特征提取，再将新 `features.json` 传给上述训练命令。训练必需字段为 `original_row_index`、`Sequence`、`Protein_seq`、`embedding_key`、`y`；`embedding_key` 为大写蛋白序列的 SHA256。分类 `y` 为 0/1，回归 `y` 为所定义的亲和力目标。替换数据时保留已有列结构。

只替换一折时，只运行该折。当前入口没有通用的 `--data` 参数，也不会自动替你划分新数据。

## 6. 模型预测

训练完成后，从对应任务的 `predict.py` 进入，用 `--run-dir` 加载刚完成的训练目录。

分类预测：

```bash
for fold in 0 1 2 3 4; do
  python interaction/predict.py \
    --fold "$fold" \
    --run-dir "generated/training/classification_fold${fold}" \
    --features generated/downstream_features/features.json \
    --output "generated/predictions/classification_fold${fold}.csv" \
    --device cuda || break
done
```

回归预测：

```bash
for fold in 0 1 2 3 4; do
  python Affinity/predict.py \
    --fold "$fold" \
    --run-dir "generated/training/regression_fold${fold}" \
    --features generated/downstream_features/features.json \
    --output "generated/predictions/regression_fold${fold}.csv" \
    --device cuda || break
done
```

直接使用参考微调权重预测时，将两个循环中的 `--run-dir ...` 一行换成 `--checkpoint-dir checkpoints`，即可跳过训练。分类加载 `checkpoints/classification/fold0_best_auc.pth` 至 `fold4_best_auc.pth`，回归加载 `checkpoints/regression/fold0_best_rmse.pth` 至 `fold4_best_rmse.pth`。CPU 预测使用 `--device cpu`。

预测结果写入指定 CSV。程序读取该任务对应折的测试数据；使用自己的数据时，应在准备该数据的仓库副本中运行。

## 7. 结果评价

入口为 `analysis/metrics.py`。完成五折预测后，分别汇总分类与回归指标：

```bash
python analysis/metrics.py --task classification \
  --predictions generated/predictions/classification_fold*.csv \
  --output generated/metrics/classification
```

```bash
python analysis/metrics.py --task regression \
  --predictions generated/predictions/regression_fold*.csv \
  --output generated/metrics/regression
```

直接检查仓库已有预测时，运行：

```bash
python analysis/metrics.py --task classification \
  --predictions results/aptamerbase_predictions.xlsx \
  --output generated/saved_classification_metrics

python analysis/metrics.py --task regression \
  --predictions results/aptadb_predictions.xlsx \
  --output generated/saved_regression_metrics
```

输出包含逐折指标；五折齐全时另生成均值和样本标准差，不重新计算 95% 置信区间。公开预测只保留 `results/` 下两份 Excel；新预测仍可使用 CSV。

## 8. MCTS 候选搜索

入口为 `MCTS/run.py`。该模块使用独立的筛选权重和第 36 层蛋白特征，初始候选位于 `MCTS/inputs/`。

以 CD4 为例：

```bash
python MCTS/run.py \
  --protein-id CD4 \
  --checkpoint /data/mcts/best_model.pt \
  --protein-embedding /data/mcts/CD4.pt \
  --output generated/mcts_cd4 \
  --device cuda
```

候选结果为 `generated/mcts_cd4/all_candidates.csv` 和 `top100.csv`。新靶点的 FASTA 记录命名为 `my_target`，初始序列 CSV 需含 `Aptamer_Sequence` 列：

```bash
python MCTS/compute_embeddings.py --model /data/esm/esm2_t36_3B_UR50D.pt   --fasta /data/my_target.fasta --output generated/mcts_features --device cuda
python MCTS/run.py --protein-id my_target --checkpoint /data/mcts/best_model.pt   --protein-embedding generated/mcts_features/my_target.pt   --initial-sequences /data/my_target_seeds.csv --allow-unverified-assets   --output generated/mcts_my_target --device cuda
```


## 9. MD 模拟

入口为 `MD/run.py`。在 `/data/md/systems/apt1..5/` 准备各体系的 `em.gro`、`mole.top`、所需 `.itp` 文件及 `index.ndx`，力场放在 `/data/md/forcefield/amber99sb-ildn.ff/`。资源校验值见 `MD/external_resources.json`。

查看候选 1、重复 1 的运行命令：

```bash
python MD/run.py \
  --apt 1 --rep 1 \
  --resources /data/md \
  --output generated/md_apt1_rep01
```

在命令末尾加 `--execute` 才正式启动模拟。`--apt` 选择候选，`--rep` 选择重复；参数文件位于 `MD/parameters/`。

## 10. 绘图

直接绘制第 6 节新生成的预测：

```bash
python analysis/reproduce.py \
  --classification-predictions generated/predictions/classification_fold*.csv \
  --regression-predictions generated/predictions/regression_fold*.csv \
  --output generated/prediction_figures
```

两个任务均需提供完整五折。该命令中的 MD 图仍读取仓库已有的数值结果。

绘制仓库已有预测和 MD 数值汇总图：

```bash
python analysis/reproduce.py --output generated/summary_figures
```

按论文图号运行对应脚本：

```bash
python plotting/fig2_regression.py
python plotting/fig3_ablation.py
python plotting/fig4_selex.py
python plotting/fig5_md.py
```

论文绘图脚本需要各自的外部输入数据，运行前修改文件顶部的 `DATA_ROOT`。图片保存到 `plotting/generated/fig2/` 至 `fig5/`。

各命令行入口可通过 `python 路径/脚本.py --help` 查看参数。
