# EG-ATrans：从数据准备到训练、预测和结果复现

EG-ATrans 用于蛋白–适配体相互作用分类和亲和力回归，并包含能量预训练、MCTS 候选搜索和分子动力学分析的相关代码。本说明按实际操作顺序给出所需文件、Python 命令及输出。

适用代码版本：[cb32e3f](https://github.com/374448357/EGATrans/tree/cb32e3fbb720c2a318121c30ff4ec2e089e84683)，核对日期：2026-11-28。下文命令在 **Linux 服务器的 Bash 终端**执行，例如 VS Code Remote-SSH 连接后的终端。除特别说明外，工作目录均为仓库根目录 `EGATrans/`。

## 1. 流程与运行入口

主模型的训练过程是：结构计算得到能量监督信号 → 能量预训练 → 下游分类或回归微调 → 测试集预测 → 指标与图表。使用已有微调权重时，可以从特征计算和预测开始，无需重新训练。

```mermaid
flowchart TD
    S[外部结构、FoldX结果和突变记录] --> L[能量标签整理]
    L --> P[全数据能量预训练]
    P --> R[亲和力回归微调]
    H[历史分类pre50预训练权重] --> C[相互作用分类微调]
    B[下游数据和固定五折划分] --> C
    B --> R
    E[ESM2第33层蛋白特征] --> C
    E --> R
    C --> CP[分类预测CSV]
    R --> RP[回归预测CSV]
    CP --> A[指标汇总与绘图]
    RP --> A
    M[独立筛选权重、第36层特征和初始序列] --> Q[MCTS候选搜索]
    D[候选结构及外部MD体系] --> MD[MD模拟与数值分析]
```

分类与回归的论文结果使用不同的预训练来源；MCTS 也有独立的模型和特征格式，不能直接串接为同一套权重流程。

| 任务 | 直接运行的文件 | 主要输出 |
|---|---|---|
| 整理能量预训练数据 | `pretrain_data/prepare.py` | 训练/验证 CSV、归一化参数、蛋白列表 |
| 计算主模型蛋白特征 | `embedding/compute.py` | 蛋白特征 `.pt` 和 `features.json` |
| 能量预训练 | `pretrain_data/run.py` | 双能量头模型及逐轮训练记录 |
| 分类微调、预测 | `interaction/run.py`、`interaction/predict.py` | 分类模型、预测概率和标签 |
| 回归微调、预测 | `Affinity/run.py`、`Affinity/predict.py` | 回归模型、还原到目标尺度的预测值 |
| 计算预测指标 | `analysis/metrics.py` | 逐折指标、五折均值和样本标准差 |
| 复算已有预测及 MD 数值 | `analysis/reproduce.py` | 指标表、预测图和 MD 汇总图 |
| MCTS 候选搜索 | `MCTS/run.py` | 候选序列和模型评分 |
| 分子动力学模拟 | `MD/run.py` | NVT/NPT/生产阶段模拟文件 |
| 按论文图号绘图 | `plotting/fig2_regression.py` 至 `fig5_md.py` | 对应图的 PNG/PDF/SVG |

`Affinity/`、`interaction/` 和 `pretrain_data/` 各自包含模型、数据读取与训练实现，不依赖 `runtime/`。`model.py`、`data.py` 等是入口调用的本目录模块；上表列出需要用户启动的脚本。

## 2. 安装

下载仓库并创建环境：

```bash
git clone https://github.com/374448357/EGATrans.git
cd EGATrans
conda create -n egatrans python=3.12 -y
conda activate egatrans
python -m pip install -r requirements-model.txt -c constraints-tested.txt
```

如果只复算已有 CSV 和绘图，最后一条可以改为：

```bash
python -m pip install -r requirements-analysis.txt -c constraints-tested.txt
```

| 项目 | 已核对的配置或要求 |
|---|---|
| 系统 | Linux x86_64；本次检查使用 CentOS Linux 8 |
| Python / PyTorch | Python 3.12.12 / PyTorch 2.7.1 |
| 数值库 | NumPy 1.26.4、pandas 2.3.1、scikit-learn 1.6.1 |
| 主模型训练 | 仅暴露一张已分配的 CUDA GPU，入口要求至少 20 GiB 空闲显存 |
| 主模型预测 | CPU 或 CUDA，使用 `--device` 选择 |
| ESM 特征计算 | CPU/CUDA 均有入口，建议使用 GPU；需要另备 ESM 权重 |
| FoldX / MD | FoldX、GROMACS 2025.1 及其资源需分别安装，不由 pip 安装 |

完整的已检查 Python 包版本见 `constraints-tested.txt`，它不是包含驱动和系统库的完整环境锁。安装后可运行 `python Affinity/predict.py --help` 查看入口参数。

## 3. 数据与权重放在哪里

### 已随仓库提供

| 内容 | 位置 |
|---|---|
| 分类数据及固定五折划分 | `interaction/data/`、`interaction/data/splits/` |
| 回归数据及固定五折划分 | `Affinity/data/`、`Affinity/data/splits/` |
| AptaDB 原始记录快照与对应关系 | `Affinity/data/aptadb/` |
| 分类 2,900 条、回归 514 条最终预测 | `results/predictions/` 中的 CSV 和 Excel |
| 论文两行预训练模型的指标及 95% CI | `results/revised_pretrained_metrics.csv` |
| 回归各折目标均值和标准差 | `Affinity/data/target_transforms/` |
| 权重文件名、epoch 和 SHA256 | 各任务 `configs/`、`results/metadata/` |
| MCTS 初始候选和历史结果表 | `MCTS/inputs/`、`MCTS/reference/` |
| 五条候选 RNA 及预测结构 | `SELEX/data/`、`SELEX/structures/` |
| MD 参数及保存的 RMSD/能量数值 | `MD/parameters/`、`MD/analysis_data/` |

### 运行时需要另行提供

GitHub 当前不包含模型权重、ESM 特征张量、完整预训练记录及完整 MD 体系。这些项目目前也没有在仓库中提供公共下载地址。**计划公开的 305 个母体配对计算数据包尚未包含在本版本中，也不等同于全数据预训练所用的 1,400 个母体配对。**

下面统一以 `/data/egatrans_resources/` 表示这些外部文件的存放目录。运行时将该路径改为你的真实路径；它不是下载地址。

```text
/data/egatrans_resources/
├── esm/
│   ├── esm2_t36_3B_UR50D.pt
│   └── esm2_t36_3B_UR50D-contact-regression.pt
├── checkpoints/
│   ├── pretraining/
│   │   ├── classification_pre50.pt
│   │   └── regression_pre10.pt
│   ├── classification/fold0_best_auc.pth ... fold4_best_auc.pth
│   └── regression/fold0_best_rmse.pth ... fold4_best_rmse.pth
├── pretraining/     # 完整突变记录、Chai/FoldX结果和原始benchmark记录
├── mcts/           # 独立筛选权重和第36层蛋白特征
└── md/             # systems/ 和 forcefield/
```

ESM 模型及配套文件按 [ESM 官方仓库](https://github.com/facebookresearch/esm)准备，保持原始文件名；主模型特征提取器会核对 `embedding/config.json` 中的 SHA256。

## 4. 先运行一个不需要权重的示例

安装分析依赖后，可以直接复算仓库内最终预测的指标：

```bash
python analysis/metrics.py --task classification --predictions results/predictions/classification_predictions.csv --output generated/demo_classification
python analysis/metrics.py --task regression --predictions results/predictions/regression_predictions.csv --output generated/demo_regression
python analysis/reproduce.py --output generated/demo_summary
```

前两条分别生成 `per_fold_metrics.csv` 和 `fivefold_mean_SD.csv`。最后一条还生成分类 ROC、回归散点图、MD 能量/RMSD 图及核对结果。成功时，`generated/demo_summary/verification.json` 中的 `status` 为 `PASS`。

论文中两个预训练模型的参考结果如下：

| 分类指标 | 五折均值 [95% CI] | 回归指标 | 五折均值 [95% CI] |
|---|---|---|---|
| AUC | 0.905 [0.879, 0.927] | RMSE | 0.903 [0.749, 1.052] |
| ACC | 0.871 [0.853, 0.888] | MAE | 0.597 [0.518, 0.687] |
| F1 | 0.757 [0.717, 0.792] | Pearson | 0.696 [0.583, 0.785] |
| MCC | 0.673 [0.622, 0.719] | C-index | 0.758 [0.713, 0.797] |

这里的命令重新计算五折指标、均值和**样本标准差**，不会重新生成上述 95% CI。CI 的已有结果保存在 `results/revised_pretrained_metrics.csv`。`analysis/tables/run.py` 使用历史对照输入，并不等于当前修订稿整张主表的复现入口。

该示例不运行模型训练，也不重新做 MD 模拟。本次服务器上分析命令为秒级；运行时间会随机器和文件系统变化。多数入口拒绝覆盖已有输出，重复执行时请改用新的输出目录。

## 5. 计算蛋白特征

对于主模型，输入为蛋白序列特征和适配体六通道 one-hot 编码。蛋白使用 ESM2 t36/3B 的**第 33 层**、2,560 维逐残基特征；适配体不需要另一个语言模型权重。

仓库中的 `embedding/proteins.csv` 已列出下游数据的 283 条唯一蛋白序列。准备好 ESM 权重后运行：

```bash
python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --output generated/downstream_features \
  --device cuda
```

输出是每条蛋白的 `.pt` 文件，以及后续训练/预测使用的 `generated/downstream_features/features.json`。该索引记录特征路径和哈希；移动特征时，应连同索引和张量一起移动。

提取器去掉 BOS/EOS，保留最多 1,022 个残基；蛋白的索引键仍取完整大写序列的 SHA256。适配体编码保留 T/U 区别，不应自行替换保存的序列。已有正确格式的特征时可跳过本步，直接指定其 `features.json`。

## 6. 用已有模型预测

### 6.1 权重与任务的对应关系

| 任务 | 预训练来源 | 五折微调 epoch，依次为 F1–F5 | 下游 padding mask |
|---|---|---|---|
| 分类 | 白蛋白子集，seed15，pre50，ipTM 加权 MSE | 242、191、180、158、172 | 关闭 |
| 回归 | 全数据，seed15，学习率 1e-5，pre10，广义回归误差 | 109、110、23、26、16 | 开启 |

预测时加载**对应折的完整微调权重**，不是直接使用预训练权重。命令中的 `--fold 0` 对应 F1，`--fold 4` 对应 F5。

### 6.2 单折预测

```bash
python interaction/predict.py \
  --fold 0 \
  --checkpoint-dir /data/egatrans_resources/checkpoints \
  --features generated/downstream_features/features.json \
  --output generated/predictions/classification_fold0.csv \
  --device cpu

python Affinity/predict.py \
  --fold 0 \
  --checkpoint-dir /data/egatrans_resources/checkpoints \
  --features generated/downstream_features/features.json \
  --output generated/predictions/regression_fold0.csv \
  --device cpu
```

程序从本任务 `configs/checkpoints.json` 找到对应权重、测试 CSV 和模型设置，并严格核对权重哈希。分类输出 `prediction_score` 和以 0.5 为阈值的 `prediction_label`；回归使用训练折的均值/标准差逆变换，输出 `prediction_value`。回归值对应数据中的 `Affinity_logP`，不能直接当作 nM 浓度或 FoldX 能量。

当前两个预测入口用于**固定五折测试集**，没有接收任意新序列 CSV 的 `--input` 参数；不要把替换文件当作现成的通用预测接口。GPU 预测可将 `--device cpu` 改为 `--device cuda`。

### 6.3 五折预测与汇总

```bash
for fold in 0 1 2 3 4; do
  python interaction/predict.py --fold "$fold" --checkpoint-dir /data/egatrans_resources/checkpoints --features generated/downstream_features/features.json --output "generated/fivefold/classification_fold${fold}.csv" --device cpu
  python Affinity/predict.py --fold "$fold" --checkpoint-dir /data/egatrans_resources/checkpoints --features generated/downstream_features/features.json --output "generated/fivefold/regression_fold${fold}.csv" --device cpu
done

python analysis/metrics.py --task classification --predictions generated/fivefold/classification_fold*.csv --output generated/fivefold_classification_metrics
python analysis/metrics.py --task regression --predictions generated/fivefold/regression_fold*.csv --output generated/fivefold_regression_metrics
```

各折输出分别保存，不需要额外的合并脚本。统计入口接受多个 CSV 并检查测试记录是否重复；不要把不同模型或重复运行的同一折同时传入。

## 7. 下游微调

### 7.1 从参考预训练权重开始

在已分配、仅暴露一张 GPU 的终端执行。以下各运行一折，共执行两个独立训练任务：

```bash
python interaction/run.py \
  --fold 0 \
  --features generated/downstream_features/features.json \
  --pretrained /data/egatrans_resources/checkpoints/pretraining/classification_pre50.pt \
  --output generated/training/classification_fold0

python Affinity/run.py \
  --fold 0 \
  --features generated/downstream_features/features.json \
  --pretrained /data/egatrans_resources/checkpoints/pretraining/regression_pre10.pt \
  --output generated/training/regression_fold0
```

训练会转移共享网络参数、重新初始化下游输出头并丢弃能量头。分类和回归分别使用本目录的 `configs/downstream.json`，各训练 300 个 epoch。运行其他折时同时更改 `--fold` 和输出目录；省略预训练参数可以开始从零训练。

| 训练输出 | 用途 |
|---|---|
| `test_selected_all_epoch_best.pt` | 300 轮中测试 AUC 最高或测试 RMSE 最低的权重 |
| `test_selected_all_epoch_predictions.csv` | 该权重的测试预测 |
| `last.pt` | 最后一轮训练状态 |
| `target_transform.json` | 回归训练折的目标均值/标准差 |
| `config.json`、`history.jsonl`、`report.json` | 参数、逐轮记录和完成情况 |
| `DONE` | 训练完成标记 |

现有论文结果采用测试集指标选择 epoch。代码保留这一历史行为；重新训练或报告固定模型的 CI 都不能消除该选择偏倚。不同硬件、依赖和重新生成的特征也可能使新训练结果不同于历史权重。

### 7.2 使用自己新训练出的权重

新训练结果使用 `--run-dir`，不要将它冒充参考权重放入 `--checkpoint-dir`：

```bash
python Affinity/predict.py \
  --fold 0 \
  --run-dir generated/training/regression_fold0 \
  --features generated/downstream_features/features.json \
  --output generated/new_run_predictions/regression_fold0.csv \
  --device cpu
```

分类同理，改用 `interaction/predict.py` 和对应分类训练目录。入口会核对任务、折号、300 轮完成状态及权重记录。

## 8. 从能量数据重新预训练

这一节需要未随 Git 提供的完整原始计算数据。**当前 `pretrain_data/run.py` 实现全数据广义回归误差方案，不能据此重建分类参考模型的白蛋白子集 MSE/pre50 训练。**

### 8.1 结构与能量计算

原流程使用既有 Chai 结构、FoldX Raw/Dif 输出和 ipTM 信息。仓库提供 CIF 转换与 FoldX RNAScan 入口，但没有一条从原始序列完整启动 Chai 的可移植命令。已有这些输出时，直接进入下一步。

如果要对已有结构运行 FoldX，先准备 FoldX 可执行文件和辅助资源：

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb --input /data/complex.cif --output generated/structure/complex.pdb
python pretrain_data/structure_tools/run.py rna-scan --input generated/structure/complex.pdb --foldx /opt/foldx/foldx --foldx-workdir /opt/foldx --output generated/foldx_scan --output-prefix 0
```

这是单结构处理示例。完整数据整理还要求历史命名、突变记录与结构/扫描记录一致；新扫描目录不能直接替代下面的全套输入。

### 8.2 整理预训练表格

| 输入 | 必需内容 |
|---|---|
| `muta_data_1700.csv` | 原始 448,928 条突变记录，含 `TargetID`、`Apta_index`、`Protein_seq`、`inplaced_Sequence`、`inplaced_energy` |
| `benchmark_records/` | 原始 `classification_records.csv`、`regression_records.csv`，用于精确配对排除 |
| `chai/` | `chai1_in/` 和 `outputs/`，包含 FASTA、PDB、Raw/Dif `.fxout` 和含 ipTM 的 `.npz`；详见 `pretrain_data/README.md` |

```bash
python pretrain_data/prepare.py \
  --source /data/egatrans_resources/pretraining/muta_data_1700.csv \
  --chai-root /data/egatrans_resources/pretraining/chai \
  --benchmark-records /data/egatrans_resources/pretraining/benchmark_records \
  --output generated/pretraining_data
```

程序匹配母体/突变记录、聚合同序列、按母体归一化能量目标、赋予 ipTM 分档权重，排除下游 benchmark 的精确蛋白–适配体配对，再按母体关联组划分训练和验证集。输出的关键文件为：

- `inputs/pretraining_train.csv`：270,681 条训练记录。
- `inputs/pretraining_validation.csv`：67,100 条验证记录。
- `inputs/normalization.csv`：母体级目标归一化参数。
- `proteins.csv`：用于预训练蛋白特征提取。

当前训练入口检查上述固定规模；305 母体公开子集不能直接替代整套输入。能量标签是结构计算得到的相对监督信号，不是实验测得的结合亲和力。

### 8.3 特征计算与预训练

```bash
python embedding/compute.py --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt --proteins generated/pretraining_data/proteins.csv --output generated/pretraining_features --device cuda

python pretrain_data/run.py --inputs generated/pretraining_data/inputs --features generated/pretraining_features/features.json --output generated/pretraining_run
```

当前执行配置为 seed15、峰值学习率 1e-5、有效 batch32/microbatch4，执行 **20 轮**，学习率调度按 300 轮预算计算。每轮保存 `epoch_0001.pt` 等权重，每 10 轮评估。该脚本没有因配置中出现 `epochs: 300` 就实际运行 300 轮。

要用新运行的第 10 轮做回归微调，使用：

```bash
python Affinity/run.py --fold 0 --features generated/downstream_features/features.json --pretraining-run generated/pretraining_run --output generated/training/regression_new_pretrain_fold0
```

这里 `--pretraining-run` 与 `--pretrained` 二选一：前者读取新运行的配置、历史和完整第 10 轮；后者核对历史参考权重的 SHA256。新运行的权重不应自动宣称产生了论文已有结果。

## 9. MCTS 候选搜索

MCTS 使用恢复的历史筛选模型、第 **36 层**蛋白特征和初始适配体序列。它与第 5–7 节的主模型预测有不同的权重及特征格式。

对于已有 CD4 资源，运行：

```bash
python MCTS/run.py \
  --protein-id CD4 \
  --checkpoint /data/egatrans_resources/mcts/best_model.pt \
  --protein-embedding /data/egatrans_resources/mcts/CD4.pt \
  --output generated/mcts_cd4 \
  --device cuda
```

仓库提供 CD4、HIV-RT、Thrombin 和 MS2CoatProtein 的初始序列。默认种子为 9，搜索 5,000 次，每次扩展 10 个子节点，生成序列长度范围为 30–80。完整参数见 `MCTS/config.json`。

输出包括 `all_candidates.csv`、`top100.csv` 和运行记录；满足筛选阈值时另写 `qualified_top100.csv`。模型评分不是实测亲和力。

对于新靶蛋白，先准备 FASTA 和含 `Aptamer_Sequence` 列的初始候选 CSV。例如 FASTA 标识为 `MY_TARGET` 时：

```bash
python MCTS/compute_embeddings.py --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt --fasta /data/egatrans_resources/mcts/new_target.fasta --output generated/mcts_features --device cuda
python MCTS/run.py --protein-id MY_TARGET --checkpoint /data/egatrans_resources/mcts/best_model.pt --protein-embedding generated/mcts_features/MY_TARGET.pt --initial-sequences /data/egatrans_resources/mcts/initial_candidates.csv --output generated/mcts_newtarget --allow-unverified-assets --device cuda
```

`--protein-id` 必须与 FASTA 标识一致。新资源使用 `--allow-unverified-assets` 明确标记为新实验；不能声称与历史搜索完全一致。具体输入约束见 `MCTS/README.md`。

## 10. 候选结构、MD 和论文绘图

### 10.1 候选结构与 MD

`SELEX/` 提供五条候选 RNA 及对应预测结构，用于查看和衔接结构分析；该目录不包含完整湿实验 SELEX 读段处理流程。`structure_mapping.json` 给出候选与结构的对应关系，不能仅按 CIF 文件编号认定候选身份。

MD 需要外部目录中已有 `systems/apt1` 至 `apt5` 的最小化体系、拓扑、索引以及 `forcefield/amber99sb-ildn.ff/`。先查看一条重复的运行命令，再正式执行：

```bash
python MD/run.py --apt 1 --rep 1 --resources /data/egatrans_resources/md --output generated/md_apt1_rep01
python MD/run.py --apt 1 --rep 1 --resources /data/egatrans_resources/md --output generated/md_apt1_rep01 --execute
```

第一条只打印命令，不产生模拟。第二条要求 GROMACS 2025.1 并检查资源哈希，依次执行 500 ps NVT、2 ns NPT、100 ns NVT 生产模拟。改变 `--apt` 和 `--rep` 可选择五个候选、每个三个重复。

`MD/run.py` 不自动完成结构预测、溶剂化或整套 MM/PBSA 后处理。仓库已有 30,030 行 RMSD 和 3,030 帧能量数值，可以直接用第 4 节命令复算；能量汇总不含熵校正，误差条为三个重复均值之间的样本标准差。

### 10.2 按 Fig 顺序出图

论文排版图的入口已写成独立 Python 文件。它们读取稿件专用的外部输入；迁移机器时，需要修改各文件顶部的 `DATA_ROOT` 并提供相同目录结构。

| 图 | 运行文件 | 主要外部输入，路径相对 `DATA_ROOT` | 输出目录 |
|---|---|---|---|
| Fig. 2 | `plotting/fig2_regression.py` | `regression_train_test_plot_20261015/plot_data.csv`、`regression_models_a4_20261015/aptatrans_pretrained_predictions.csv` | `plotting/generated/fig2/` |
| Fig. 3 | `plotting/fig3_ablation.py` | `ablation_results_20261119/snapshot.json` | `plotting/generated/fig3/` |
| Fig. 4 | `plotting/fig4_selex.py` | `fig3_table3_20260919/revision_v2_fig3/source_data/` 下的三张序列/汇总/距离表 | `plotting/generated/fig4/` |
| Fig. 5 | `plotting/fig5_md.py` | `fig4_text_refined_20261120/`、`fig4_interface_focus_20261124/` 下的数值、结构、渲染图及视角文件 | `plotting/generated/fig5/` |

准备好输入后，执行 `python plotting/fig2_regression.py` 等对应命令；不需要额外封装。四个脚本按图号排列，但其历史输入快照未自动替换为当前修订稿的全部最新实验。重新生成图后仍需核对稿件所用数据版本。当前没有自动生成 Fig. 1 架构示意图的脚本。

## 11. 已验证范围和当前缺口

2026-11-28 的代码目录调整已完成以下检查：

- 分类、回归、预训练目录的入口及配置检查；可以在单独复制的任务目录中启动。
- 分类五折和回归五折共 10 个已保存微调模型的抽样输出比较。
- 同一 CPU 环境下，一整折分类 580 条、一整折回归 103 条预测与调整前代码逐条完全一致；与保存表格相比的微小浮点差异不影响该折指标的三位小数。
- 模型初始化、预训练参数转移、一次前向/反向与参数更新的比较；已有 CSV/Excel 和结果汇总核对。

上述检查没有重新训练完整模型，也没有重新执行全套 MCTS、Chai/FoldX、MD 或论文排版图。完整复现仍需要补齐以下资源或入口：

| 部分 | 当前还需要什么 |
|---|---|
| 参考模型推理 | 公开预训练/微调权重下载位置，或由使用者提供这些文件；蛋白特征另行计算 |
| 从头重建两套预训练 | 完整原始计算数据；分类子集 MSE/pre50 对应的训练入口尚未纳入当前预训练命令 |
| 305 母体计算数据公开 | 将已计划的数据包与字段说明正式加入发布，并明确它与完整训练集的区别 |
| 当前主表全部 CI | 将当前最终预测与对应统计入口完整连接；已有历史对照入口不能代替 |
| 任意新配对的主模型预测 | 当前固定五折预测入口尚无通用新数据参数 |
| 完整搜索、结构和 MD 复现 | 历史筛选权重、结构预测运行信息、完整模拟体系和后处理资源 |
| 论文 Fig. 2–5 | 提供对应输入快照，并核对其与当前修订稿结果的版本对应 |

## 12. 本说明参考的仓库写法

参考的是文档的组织方式和可操作程度，不代表 EG-ATrans 的模型方法来自这些项目。

| 仓库及论文 | 本说明采用的写法 |
|---|---|
| [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion)，[Nature 2023](https://www.nature.com/articles/s41586-023-06415-8) | 先写安装与资源，再给基础运行示例，随后解释参数及输出文件 |
| [scGPT](https://github.com/bowang-lab/scGPT)，[Nature Methods 2024](https://www.nature.com/articles/s41592-024-02201-0) | 单列预训练模型及其用途，明确权重与下游微调入口 |
| [scFoundation](https://github.com/biomap-research/scFoundation/tree/main/model)，[Nature Methods 2024](https://www.nature.com/articles/s41592-024-02305-7) | 按输入准备、预测、参数与微调依次说明，并解释结果核对及数值差异 |

以上仓库已在 2026-11-28 查阅；这不是 Nature 统一规定的 README 模板。EG-ATrans 的具体命令和可用状态以本仓库代码及文件为依据。
