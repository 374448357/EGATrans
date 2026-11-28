# EG-ATrans

[English](README.md) · [输入字段](docs/DATA_SCHEMA_ZH.md) · [外部资源](docs/AVAILABILITY_ZH.md)

EG-ATrans 用于蛋白–适配体相互作用分类和亲和力回归。下面按实际操作顺序说明数据生成、能量预训练、下游训练和预测，以及候选搜索和结构分析。每个阶段独立成章，运行命令均在 Linux / VS Code Remote-SSH 的 Bash 终端执行。

**流程：安装 → 数据处理与 FoldX → 特征提取 → 预训练 → 下游微调 → 预测 → 评价 → MCTS → MD → 绘图。**

| 章节 | 要完成的事情 |
|---|---|
| [1. 安装](#installation) | 创建环境，准备软件和外部资源 |
| [2. 数据处理与 FoldX](#data) | 使用已有数据，或从已有结构计算能量、整理标签 |
| [3. 特征提取](#features) | 将蛋白序列转为 ESM2 特征 |
| [4. 能量预训练](#pretraining) | 理解模型结构与参数，训练双能量头网络 |
| [5. 下游微调](#finetuning) | 用已有数据训练分类/回归；准备自己的有标签数据 |
| [6. 预测](#prediction) | 使用刚训练的模型或历史参考权重 |
| [7. 评价](#evaluation) | 计算分类、回归指标，核对已有结果 |
| [8. MCTS](#mcts) | 使用筛选模型搜索候选序列 |
| [9. MD](#md) | 对准备好的候选体系运行分子动力学模拟 |
| [10. 绘图](#plotting) | 绘制数值汇总图与论文各 Fig |

使用已有预训练权重时，可从第 3、5 章开始；已有微调权重时，从第 3、6 章开始；只查看已有预测的指标和图片，可直接看第 7、10 章。分类参考结果使用历史子集 pre50，回归使用全数据 pre10；MCTS 使用独立的历史筛选权重，不直接串接五折微调输出。

除“自己的数据”小节明确说明外，命令均从仓库根目录 `EGATrans/` 执行。重复运行时更换输出目录，程序通常拒绝覆盖已有结果。

<a id="installation"></a>

## 1. 安装

### 安装

```bash
git clone https://github.com/374448357/EGATrans.git
cd EGATrans
conda create -n egatrans python=3.12 -y
conda activate egatrans
python -m pip install -r requirements-model.txt -c constraints-tested.txt
```

| 项目 | 版本或要求 |
|---|---|
| 已检查的系统 | Linux x86_64，CentOS Linux 8 |
| Python / PyTorch | 3.12.12 / 2.7.1 |
| NumPy / pandas / scikit-learn | 1.26.4 / 2.3.1 / 1.6.1 |
| fair-esm / ViennaRNA | 2.0.0 / 2.7.1 |
| 主模型训练 | 一张已分配的 CUDA GPU；训练入口检查空闲显存至少 20 GiB |
| 主模型预测 | CPU 或 CUDA；通过 `--device` 指定 |
| FoldX、GROMACS | 单独安装；MD 入口要求 GROMACS 2025.1 |

其他 Python 包版本见 [constraints-tested.txt](constraints-tested.txt)。只需复算已有预测、绘制数值图时，可将最后一条安装命令换为 `python -m pip install -r requirements-analysis.txt -c constraints-tested.txt`。

### 数据与模型位置

仓库已包含下游数据、固定五折划分、最终预测 CSV/Excel、MD 数值结果和代码。模型权重、ESM 权重与特征、完整预训练计算数据以及完整 MD 体系需要另行准备；当前仓库尚未提供这些研究权重和大文件的公共下载地址。

下文用 `/data/egatrans_resources/` 作为外部资源根目录，执行时替换成实际位置：

```text
/data/egatrans_resources/
├── esm/
│   ├── esm2_t36_3B_UR50D.pt
│   └── esm2_t36_3B_UR50D-contact-regression.pt
├── checkpoints/
│   ├── pretraining/
│   │   ├── classification_pre50.pt
│   │   └── regression_pre10.pt
│   ├── classification/       # fold0_best_auc.pth 至 fold4_best_auc.pth
│   └── regression/           # fold0_best_rmse.pth 至 fold4_best_rmse.pth
├── pretraining/
│   ├── muta_data_1700.csv
│   ├── benchmark_records/   # 原始分类和回归 benchmark 记录
│   └── chai/                # chai1_in/、outputs/，含结构与能量结果
├── mcts/                    # 历史筛选权重及第 36 层特征
└── md/                      # systems/、forcefield/
```

ESM2 原始权重及配套文件见 [ESM 官方仓库](https://github.com/Biohub/esm-archive)。特征提取器检查文件名及 `embedding/config.json` 中的哈希。研究权重的对应关系见两个任务的 `configs/checkpoints.json` 和 `results/metadata/pretraining_profiles.json`。

<a id="data"></a>

## 2. 数据处理与 FoldX 能量计算

### 2.1 下游分类与回归数据

使用仓库内已有的划分，不重新随机分折：

| 任务 | 数据目录 | 输入列 | 目标 |
|---|---|---|---|
| 相互作用分类 | `interaction/data/splits/` | `Protein_seq`、`Sequence`、`embedding_key` | `y`，0/1 标签 |
| 亲和力回归 | `Affinity/data/splits/` | `Protein_seq`、`Sequence`、`embedding_key` | `y`，对应 `Affinity_logP` |

`embedding_key` 是完整大写蛋白序列的 SHA256，用于寻找同一条蛋白的特征。划分 CSV 还保留原始记录编号与配对标识；不要在预测时重新排序后用行号猜测对应关系。完整字段说明见 [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md)。

| 论文折号 | 命令参数 | 分类训练 / 测试条数 | 回归训练 / 测试条数 |
|---|---|---|---|
| F1 | `--fold 0` | 2,314 / 580 | 411 / 103 |
| F2 | `--fold 1` | 2,309 / 580 | 411 / 103 |
| F3 | `--fold 2` | 2,306 / 580 | 410 / 103 |
| F4 | `--fold 3` | 2,313 / 580 | 411 / 103 |
| F5 | `--fold 4` | 2,311 / 580 | 411 / 102 |

五折测试预测共 2,900 条分类记录和 514 条回归记录。表中训练集条数以实际保存的划分为准，不按总样本数的 80% 推算。回归 Excel 另记录 79 条未进入这组预测的条目。

### 2.2 从已有结构运行 FoldX

预训练读取已有 Chai/FoldX 计算结果。对于单个已有结构，仓库提供以下转换和扫描入口：

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input /data/complex.cif \
  --output generated/structure/complex.pdb

python pretrain_data/structure_tools/run.py rna-scan \
  --input generated/structure/complex.pdb \
  --foldx /opt/foldx/foldx \
  --foldx-workdir /opt/foldx \
  --output generated/foldx_scan \
  --output-prefix 0
```

第一条将 CIF 转成 PDB；第二条调用 FoldX 的 `RNAScan`，使用 `--complexWithRNA=true` 计算 RNA 突变扫描。`--foldx` 指向可执行文件，`--foldx-workdir` 指向 FoldX 辅助资源目录，`--output-prefix` 指定输出前缀。结果写入 `generated/foldx_scan/`，其中 Raw 文件用于获取 WT/突变体能量，Dif 文件用于核对能量差，`foldx.log` 记录运行信息。

这两条命令处理单个已有结构；完整训练数据整理还需要原始突变表、匹配的结构、Raw/Dif 扫描文件与 ipTM。当前仓库没有从原始序列批量启动 Chai、自动生成完整训练集的一条龙命令。

| 完整数据输入 | 内容 |
|---|---|
| `muta_data_1700.csv` | 448,928 条原始记录；包含 `TargetID`、`Apta_index`、`Protein_seq`、`inplaced_Sequence`、`inplaced_energy` |
| `benchmark_records/` | `classification_records.csv`、`regression_records.csv`，各含 `Protein_seq`、`Sequence` |
| `chai/chai1_in/` | 按 `{Apta_index}_{TargetID}` 命名的 FASTA，包含蛋白与 RNA |
| `chai/outputs/` | 对应结构、Raw/Dif `.fxout` 和包含 `iptm` 的 `.npz`；具体层级见 `pretrain_data/README.md` |

### 2.3 整理预训练标签

准备好上述原始表、结构和扫描结果后运行：

```bash
python pretrain_data/prepare.py \
  --source /data/egatrans_resources/pretraining/muta_data_1700.csv \
  --chai-root /data/egatrans_resources/pretraining/chai \
  --benchmark-records /data/egatrans_resources/pretraining/benchmark_records \
  --output generated/pretraining_data
```

处理顺序与标签定义：

1. 匹配突变体与对应 WT 的 Raw 能量，定义 `E = E_mutant`、`delta = E_mutant − E_WT`，并核对 Dif 记录。
2. 排除与下游 benchmark 完全相同的蛋白–适配体配对，共排除 13,770 条原始观测。
3. 对同一母体中的相同序列取平均；在每个母体内部，分别对 E 和 delta 做 min–max 归一化，得到 `y_E` 与 `y_delta`。
4. 按 ipTM 分档赋权：`ipTM > 0.4` 时为 0.4；`0.25 < ipTM ≤ 0.4` 时为 0.25；其余为 0.1。
5. 将存在相同蛋白–RNA 配对的母体连接为组，以 seed 3 将 20% 的关联组分到内部验证集。

| 输出 | 内容 | 下一步用途 |
|---|---|---|
| `generated/pretraining_data/inputs/pretraining_train.csv` | 270,681 条，含 `Sequence`、`embedding_key`、`y_E`、`y_delta`、`weight` | 预训练 |
| `generated/pretraining_data/inputs/pretraining_validation.csv` | 67,100 条，同样字段 | 内部验证 |
| `generated/pretraining_data/inputs/normalization.csv` | 母体级归一化参数 | 标签追溯 |
| `generated/pretraining_data/proteins.csv` | 152 条唯一蛋白序列 | 特征提取 |

完整配方来自 1,400 个母体配对、归一化后共 337,781 条记录。计划公开的 **305 个母体配对计算数据包需要单独说明覆盖范围，当前尚未包含在 Git 中，不能直接替代这里的完整训练输入**。这些能量是结构计算监督信号；母体内归一化后不具有统一的绝对能量尺度，也不是实验测得的亲和力。精确配对排除不等于蛋白完全不重叠。

<a id="features"></a>

## 3. 特征提取

主模型使用 ESM2 t36/3B **第 33 层**的 2,560 维逐残基特征。ESM 参数冻结，使用 float32 和评估模式；去除 BOS/EOS，长蛋白仅保留前 1,022 个残基。适配体在训练或预测时转换为六通道 one-hot，保留 T/U 区别。

先提取预训练数据的特征，再提取下游数据的特征：

```bash
python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --proteins generated/pretraining_data/proteins.csv \
  --output generated/pretraining_features \
  --device cuda

python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --proteins embedding/proteins.csv \
  --output generated/downstream_features \
  --device cuda
```

第二条使用仓库已提供的 283 条下游唯一蛋白序列。两个输出目录分别包含 `.pt` 张量和 `features.json`；后续 `--features` 参数传入的是索引文件路径。索引与其引用的张量应放在一起。若直接使用参考预训练权重进行微调，只需运行第二条。

<a id="pretraining"></a>

## 4. 能量预训练

### 4.1 模型结构与共有参数

两路序列分别投影和编码，随后以适配体表示作为 Q、蛋白表示作为 K/V 进行跨注意力计算。融合特征经残差、LayerNorm 和前馈层后，在适配体位置上池化，再送入任务输出头。

| 参数 | 实际设置 | 说明 |
|---|---|---|
| 适配体输入维度 | 6 | 未知/填充通道及 A、T、C、G、U |
| 蛋白输入维度 | 2,560 | ESM2 第 33 层特征 |
| 隐藏维度 `d_model` | 256 | 两路输入分别线性投影到此维度 |
| 注意力头数 `nhead` | 8 | 每头 32 维 |
| 编码器层数 | 每路 3 层 | 蛋白与适配体各一套 Transformer 编码器 |
| 编码器前馈维度 | 256 | 激活函数 ReLU |
| 编码器 dropout | 0.1 | 使用当前 PyTorch 层的默认值 |
| 位置编码 | 可学习的 `1700 × 256` 嵌入表 | 两路使用同一张位置嵌入表 |
| 跨注意力 | 1 个模块、8 头、dropout 0 | Q 为适配体，K/V 为蛋白 |
| 跨注意力后的前馈层 | `256 → 256 → 256` | GELU，残差与 LayerNorm |
| 下游输出头 | `Linear(256, 1)` | 分类输出 logit，回归输出标准化目标值 |
| 预训练输出头 | 两个 `Linear(256, 1)` | 分别预测归一化 delta 和 E |
| 下游网络参数量 | 3,863,297 | 不包括冻结的 ESM2 |
| 线性层初始化 | Xavier normal，bias 为 0 | 可学习位置嵌入初始标准差为 0.02 |

以上数值来自实际调用的 `backbone()`，不是 `DualSeqAttentionDecoder` 构造函数中未被采用的默认宽度。网络实现分别位于 `pretrain_data/model.py`、`interaction/model.py` 和 `Affinity/model.py`。

**填充处理随参考模型而异：**两套能量预训练保留历史的无 mask 计算；分类参考微调与预测也关闭 padding mask，并对适配体维度直接平均；回归参考微调与预测开启 padding mask，池化只平均有效适配体位置。

### 4.2 两套参考预训练参数

| 参数 | 分类所用预训练 | 回归所用预训练 |
|---|---|---|
| 数据 | 历史白蛋白子集：1,057 训练 / 295 验证 | 全数据：270,681 训练 / 67,100 验证 |
| 随机种子 | 15 | 15 |
| 优化器 | AdamW | AdamW |
| 目标峰值学习率 | `1e-4` | `1e-5` |
| Weight decay | `1e-5` | `1e-5` |
| 有效 batch / microbatch | 32 / 4 | 32 / 4 |
| 梯度裁剪最大范数 | 1.0 | 1.0 |
| 学习率调度预算 | 300 epoch | 300 epoch |
| Warmup | 总优化步数的 10%，约 30 epoch | 总优化步数的 10%，约 30 epoch |
| 最小学习率 | `1e-6` | `1e-6` |
| 实际执行轮数 | 300 | 20 |
| 内部验证间隔 | 10 epoch | 10 epoch |
| 优化目标 | ipTM 加权 MSE，双头平均 | ipTM 加权广义回归误差，`q=0.7`，双头平均 |
| 用于下游的权重 | 第 50 轮，内部验证双头平均 MSE 最低 | 固定第 10 轮 |
| 整理后的文件名 | `classification_pre50.pt` | `regression_pre10.pt` |

AdamW 使用代码中未覆盖的 PyTorch 默认 `betas=(0.9, 0.999)`、`eps=1e-8`。学习率按优化步更新：先线性预热，再余弦下降，并以 `1e-6` 为下限。表中的 `lr` 是调度目标峰值，不代表每一步的恒定学习率。回归预训练只执行 20 轮，仍处于按 300 轮预算设定的预热阶段。

分类 pre50 的参数根据对应历史训练配置和报告核对；当前公开的 `pretrain_data/run.py` 对应右列的全数据配方，不能用这条命令重建左列的子集 MSE 运行。参考权重身份见 [pretraining_profiles.json](results/metadata/pretraining_profiles.json)。

### 4.3 运行全数据预训练

输入是第 2 章生成的训练/验证 CSV，以及第 3 章生成的预训练特征。运行：

```bash
python pretrain_data/run.py \
  --inputs generated/pretraining_data/inputs \
  --features generated/pretraining_features/features.json \
  --output generated/pretraining_run
```

主要参数位于 [pretrain_data/config.json](pretrain_data/config.json) 的 `pretraining` 和 `execution` 字段。实际执行 20 轮，由 `execution.stop_after_epoch` 控制；`pretraining.epochs=300` 用于调度预算。历史描述性字段中的其他种子或归档轮数不代表该入口会自动执行那些实验。

对于样本 i、能量头 h，先计算平方误差 `e_ih = (prediction_ih − target_ih)²`，再计算：

```text
g(e) = ((1 + e)^q − 1) / q,  q = 0.7
L_pretrain = mean_over_samples_and_two_heads(weight_i × g(e_ih))
```

实现使用 `expm1(q * log1p(e)) / q`。顺序是逐样本变换、ipTM 加权，再平均；不能先将所有样本的 MSE 平均后再变换。两能量头没有额外的相对权重系数。

运行目录中每轮保存 `epoch_0001.pt` 等权重，每 10 轮保存评估结果，并记录配置、训练历史和完成状态。用于下一步新模型回归微调的是 `generated/pretraining_run/epoch_0010.pt`；通过下游的 `--pretraining-run` 参数传入整个运行目录，程序会核对该轮训练是否完整。

<a id="finetuning"></a>

## 5. 下游微调

### 5.1 训练参数

从能量预训练转移时，复制共享序列网络，丢弃两个能量输出头，重新初始化下游 `Linear(256,1)`。共享序列网络和新输出头均参与微调；ESM2 特征保持冻结。

| 参数 | 分类 `interaction/` | 回归 `Affinity/` |
|---|---|---|
| 参考预训练 | 白蛋白子集 pre50 | 全数据 pre10 |
| Seed | 42 | 42 |
| 训练轮数 | 300 | 300 |
| 优化器 | Adam | AdamW |
| 目标峰值学习率 | `1e-4` | `1e-4` |
| Weight decay | `1e-8` | `1e-8` |
| 有效 batch | 32 | 32 |
| Microbatch | 不拆分，直接 batch 32 | 4，累积至 32 |
| 评估 batch | 32 | 4 |
| Warmup / 调度 | 10% 优化步数 / 余弦下降 | 10% 优化步数 / 余弦下降 |
| 最小学习率 | `1e-6` | `1e-6` |
| 梯度裁剪 | 当前分类循环未启用 | 最大范数 1.0 |
| Padding mask | 关闭 | 开启 |
| 目标变换 | 原始 0/1 标签 | 本折训练集均值/标准差标准化，`std(ddof=0)` |
| 采样 / 增强 | 类别逆频率有放回采样；弱、强、负增强 | Microbatch 内 mixup，`alpha=1.0` |
| 损失 | 三项 BCE + 一致性 + 负样本间隔损失 | 广义回归损失，`q=0.7`、`eps=1e-8` |
| 每轮评估 | 是 | 是 |
| 分类判定阈值 | 0.5 | 不适用 |
| 历史参考模型选择 | 全部 300 轮中测试 AUC 最高 | 全部 300 轮中测试 RMSE 最低 |

优化器的 `betas=(0.9, 0.999)`、`eps=1e-8` 均使用 PyTorch 默认值。参数来源是各任务的 `configs/downstream.json`、`configs/pretraining_profile.json` 和训练实现；`q` 等损失参数由 `losses.py` 定义。预训练来源的 profile 会覆盖通用配置中的 padding mask 设置，因此不能只看 `diagnostic_options` 判断分类的实际设置。

**分类增强与五项损失。**类别采样使用 `WeightedRandomSampler`，单样本权重为所属类别数量的倒数，每轮有放回抽取与训练集等量的样本。弱增强以等概率选择序列逆序，或末尾追加三个相同的 U/A 碱基。强增强依据 ViennaRNA 配对概率计算位置熵，按 `H_i/H_max` 选择候选位置；负增强使用 `1−H_i/H_max`。两者每条序列最多突变三个位置，替换碱基从 A/U/C/G/T 中排除原碱基后选择。当前采用 `probabilistic` 模式，构造函数中的熵阈值 0.75 不参与该模式的筛选。

```text
L_classification = BCE(original, y) + BCE(weak, y) + BCE(strong, y)
                 + MSE(sigmoid(weak), sigmoid(strong))
                 + mean(max(0, 0.3 − (sigmoid(original) − sigmoid(negative))²))
```

五项损失权重均为 1：损失平衡器的 `log_vars` 固定在 0，没有被优化。代码还计算温度 0.07 的对比项，但未加入用于反向传播的总损失；参考分类训练也未启用额外 mixup。因此不能把该运行描述为使用了可学习损失权重或优化了 InfoNCE。

**回归 mixup 与损失。**每个 microbatch 内采样 `lambda ~ Beta(1,1)`，对蛋白特征和适配体 one-hot 做同样的混合；配对范围是该 microbatch 的最多 4 条记录。先计算标准化目标尺度上的混合 MSE，再进行广义变换：

```text
e = lambda × mean((prediction − y_a)²)
  + (1 − lambda) × mean((prediction − y_b)²)
L_regression = ((1 + e + 1e-8)^0.7 − 1) / 0.7
```

这里先在 microbatch 内求 MSE 均值，与预训练的逐样本变换顺序不同。有效 batch 32 通过梯度累积实现；其 mixup 和历史填充行为不等于直接用 batch 32 一次前向计算。

### 5.2 使用仓库已有数据训练

输入为仓库已有五折 CSV、任务对应的预训练权重和蛋白特征。下列循环按顺序运行五折分类和五折回归；使用第 3 章生成的下游特征：

```bash
for fold in 0 1 2 3 4; do
  python interaction/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained /data/egatrans_resources/checkpoints/pretraining/classification_pre50.pt \
    --output "generated/training/classification_fold${fold}"

  python Affinity/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained /data/egatrans_resources/checkpoints/pretraining/regression_pre10.pt \
    --output "generated/training/regression_fold${fold}"
done
```

只运行一折时，使用其中一条命令并将 `--fold` 设为 0–4。`--pretrained` 加载的是预训练权重，不是已经微调过的五折模型。

### 5.3 从本次新预训练结果继续回归微调

如果执行了第 4.3 节，可改用以下命令；它从新运行目录读取第 10 轮模型：

```bash
for fold in 0 1 2 3 4; do
  python Affinity/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretraining-run generated/pretraining_run \
    --output "generated/training/regression_new_pretrain_fold${fold}"
done
```

`--pretrained` 和 `--pretraining-run` 二选一；都省略时从随机初始化的任务网络开始训练。前者校验参考权重身份，后者校验新预训练配置和第 10 轮记录。更换预训练来源会得到新的实验结果，不能自动视为已恢复历史模型。

### 5.4 训练输出与选模

| 输出文件 | 用途 |
|---|---|
| `test_selected_all_epoch_best.pt` | 全部 300 轮中选中的测试指标最优模型 |
| `test_selected_all_epoch_predictions.csv` | 该模型在本折测试集上的预测 |
| `last.pt` | 最后一轮模型与训练状态 |
| `target_transform.json` | 回归训练折均值与标准差，预测时用于逆变换 |
| `config.json`、`history.jsonl`、`report.json` | 有效参数、逐轮指标、模型选择和完成记录 |
| `DONE` | 训练完成标记 |

参考微调权重的选中轮数依次为：分类 F1–F5 **242、191、180、158、172**；回归 F1–F5 **109、110、23、26、16**。训练中的 patience=30 观察器只记录触发状态，不会提前停止 300 轮训练。

参考结果使用了测试集指标选模，回归 pre10 的选择也曾参考 F3。它们应标明为历史探索性结果，不能描述成独立验证集选模的无偏五折评估。固定权重的置信区间不会消除这类选择偏倚。

### 5.5 使用自己的有标签数据训练

当前入口从任务目录读取划分文件。下面以**新的回归数据、一个训练/测试划分**为例，保留现有训练实现，在独立仓库副本中准备输入。

**第一步：准备 CSV。**将自己的数据划分成 `/data/my_dataset/train.csv` 和 `/data/my_dataset/test.csv`。两张表至少包含以下列：

| 列名 | 内容 |
|---|---|
| `original_row_index` | 原始数据中的唯一整数编号；训练与测试编号不重复 |
| `Protein_seq` | 非空的蛋白质单字母序列 |
| `Sequence` | 非空适配体序列，保留 T/U 区别 |
| `y` | 数值型回归标签；明确自己的单位和变换方式 |

使用自己的回归标签时，输出会还原到该 `y` 的尺度，不会自动转换成论文的 `Affinity_logP`。训练与测试目标应具有非零方差，并至少包含两个样本。若做分类，`y` 应为 0/1，训练集和测试集均须包含两个类别。

**第二步：在独立副本中准备文件。**本小节的后续命令均在 `EGATrans-custom/` 内执行：

```bash
git clone https://github.com/374448357/EGATrans.git EGATrans-custom
cd EGATrans-custom
```

下面这段 Python 读取上述两张 CSV，生成蛋白索引，替换副本内的第一折输入，并更新这两个输入文件的校验值。它不修改模型代码，也不启动训练。

```bash
python - <<'PY'
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

task_dir, prefix = Path("Affinity"), "regression"
source = Path("/data/my_dataset")
frames = {}
for split in ("train", "test"):
    df = pd.read_csv(source / f"{split}.csv")
    required = ["original_row_index", "Protein_seq", "Sequence", "y"]
    assert set(required) <= set(df.columns)
    assert len(df) >= 2 and df[required].notna().all().all()
    assert df.original_row_index.is_unique
    assert pd.to_numeric(df.original_row_index).mod(1).eq(0).all()
    for col in ("Protein_seq", "Sequence"):
        df[col] = df[col].astype(str).str.strip().str.upper()
        assert df[col].str.fullmatch(r"[A-Z]+").all()
    assert df.Sequence.str.len().le(1697).all()
    df["y"] = pd.to_numeric(df.y)
    assert np.isfinite(df.y).all() and df.y.nunique() > 1
    if prefix == "classification":
        assert set(df.y.unique()) == {0, 1}
    df["embedding_key"] = df.Protein_seq.map(
        lambda seq: hashlib.sha256(seq.encode()).hexdigest())
    frames[split] = df
assert set(frames["train"].original_row_index).isdisjoint(frames["test"].original_row_index)
assert set(zip(frames["train"].Protein_seq, frames["train"].Sequence)).isdisjoint(
    zip(frames["test"].Protein_seq, frames["test"].Sequence))
manifest_path = task_dir / "data_manifest.json"
manifest = json.loads(manifest_path.read_text())
for split, df in frames.items():
    rel = f"data/splits/{prefix}_{split}_1.csv"
    df.to_csv(task_dir / rel, index=False)
    manifest[rel] = hashlib.sha256((task_dir / rel).read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
proteins = pd.concat(list(frames.values()))[["embedding_key", "Protein_seq"]].drop_duplicates()
proteins["length"] = proteins.Protein_seq.str.len()
proteins.to_csv("custom_proteins.csv", index=False)
PY
```

1697 的长度限制为分类弱增强追加的三个碱基预留位置。该示例仅配置第一折；不要在这个副本直接运行五折循环，否则其余折仍是仓库原数据。做自己的五折实验时，应提供并替换全部十张训练/测试 CSV，逐个更新对应校验值，并由全部输入生成蛋白列表；各折测试记录的编号应全局唯一。

**第三步：提取新蛋白特征并训练。**

```bash
python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --proteins custom_proteins.csv \
  --output generated/custom_features \
  --device cuda
```

```bash
python Affinity/run.py \
  --fold 0 \
  --features generated/custom_features/features.json \
  --pretrained /data/egatrans_resources/checkpoints/pretraining/regression_pre10.pt \
  --output generated/custom_regression_f0
```

**自己的分类数据：**在新的副本中，将准备代码中的 `task_dir, prefix` 改为 `Path("interaction"), "classification"`，读取自己的分类 CSV，按上面步骤生成特征，然后运行：

```bash
python interaction/run.py \
  --fold 0 \
  --features generated/custom_features/features.json \
  --pretrained /data/egatrans_resources/checkpoints/pretraining/classification_pre50.pt \
  --output generated/custom_classification_f0
```

省略 `--pretrained` 可训练随机初始化的任务网络。需要调整超参数时，在该副本中修改对应配置，并同步更新它在任务 `data_manifest.json` 中的 SHA256；入口目前没有 `--lr` 或 `--epochs` 开关。使用自己的数据仍会沿用测试指标选模规则；若需要独立测试评估，应另外设计验证集选模流程，现有入口不会自动提供。

训练完成后，用 `--run-dir` 加载自己的模型。例如回归预测：

```bash
python Affinity/predict.py \
  --fold 0 \
  --run-dir generated/custom_regression_f0 \
  --features generated/custom_features/features.json \
  --output generated/custom_regression_predictions.csv \
  --device cpu
```

分类对应使用 `interaction/predict.py` 和 `generated/custom_classification_f0`。预测仍读取这个副本的第一折测试数据。完成本小节后，后续论文参考数据示例应回到原始 `EGATrans/` 目录执行。


<a id="prediction"></a>

## 6. 预测

### 6.1 使用刚完成的微调模型

`--run-dir` 指向第 5.2 节各折的训练输出。下面重新加载所选模型并输出测试预测：

```bash
for fold in 0 1 2 3 4; do
  python interaction/predict.py \
    --fold "$fold" \
    --run-dir "generated/training/classification_fold${fold}" \
    --features generated/downstream_features/features.json \
    --output "generated/predictions/classification_fold${fold}.csv" \
    --device cpu

  python Affinity/predict.py \
    --fold "$fold" \
    --run-dir "generated/training/regression_fold${fold}" \
    --features generated/downstream_features/features.json \
    --output "generated/predictions/regression_fold${fold}.csv" \
    --device cpu
done
```

如果回归训练来自第 5.3 节，将回归 `--run-dir` 中的 `regression_fold` 改为 `regression_new_pretrain_fold`。CUDA 预测只需改为 `--device cuda`。

### 6.2 直接使用历史微调权重

已有参考五折模型时，可跳过预训练和微调，完成下游特征准备后直接预测。以第一折为例：

```bash
python interaction/predict.py \
  --fold 0 \
  --checkpoint-dir /data/egatrans_resources/checkpoints \
  --features generated/downstream_features/features.json \
  --output generated/reference_predictions/classification_fold0.csv \
  --device cpu

python Affinity/predict.py \
  --fold 0 \
  --checkpoint-dir /data/egatrans_resources/checkpoints \
  --features generated/downstream_features/features.json \
  --output generated/reference_predictions/regression_fold0.csv \
  --device cpu
```

其他折同时修改 `--fold` 和输出文件名。程序按本任务 `configs/checkpoints.json` 读取对应权重并校验 SHA256；默认 profile 为 `pretrained`。

| 输出列 | 含义 |
|---|---|
| 分类 `prediction_score` | logit 经 sigmoid 得到的概率 |
| 分类 `prediction_label` | 概率按阈值 0.5 转换的 0/1 标签 |
| 回归 `prediction_value` | 使用训练折均值与标准差逆变换后的 `Affinity_logP` 预测 |

回归输出不能直接解释为 nM 浓度或 FoldX 能量。当前两个 `predict.py` 读取任务目录内的测试 CSV。自己的有标签数据可按第 5.5 节准备并用 `--run-dir` 预测；当前没有直接接收任意新配对 CSV 的 `--input` 参数。

<a id="evaluation"></a>

## 7. 评价

### 7.1 评价新预测

对第 6.1 节的五折输出运行：

```bash
python analysis/metrics.py \
  --task classification \
  --predictions generated/predictions/classification_fold*.csv \
  --output generated/metrics/classification

python analysis/metrics.py \
  --task regression \
  --predictions generated/predictions/regression_fold*.csv \
  --output generated/metrics/regression
```

输出 `per_fold_metrics.csv` 和 `fivefold_mean_SD.csv`。主表均值是五折指标的等权平均，不是先合并全部样本再算一次指标；SD 是五折间样本标准差。传入同一模型、同一运行的五个测试 CSV，避免重复加入某一折。

### 7.2 评价仓库已有预测

不需要 GPU 或模型权重即可运行：

```bash
python analysis/metrics.py --task classification --predictions results/predictions/classification_predictions.csv --output generated/saved_classification_metrics
python analysis/metrics.py --task regression --predictions results/predictions/regression_predictions.csv --output generated/saved_regression_metrics
```

已有最终预测 CSV/Excel 位于 `results/predictions/`，修订稿中两行预训练结果为：

| 分类指标 | 五折均值 [95% CI] | 回归指标 | 五折均值 [95% CI] |
|---|---|---|---|
| AUC | 0.905 [0.879, 0.927] | RMSE | 0.903 [0.749, 1.052] |
| ACC | 0.871 [0.853, 0.888] | MAE | 0.597 [0.518, 0.687] |
| F1 | 0.757 [0.717, 0.792] | Pearson | 0.696 [0.583, 0.785] |
| MCC | 0.673 [0.622, 0.719] | C-index | 0.758 [0.713, 0.797] |

这几条命令重新计算均值和 SD，**不重新生成 95% CI**。上述 CI 保存在 `results/revised_pretrained_metrics.csv`。`analysis/tables/run.py` 使用历史对照输入，并未接好当前修订稿全部最终预测，不能用它代替当前整张主表的复现。

需要重新生成 AptaDB 原始记录与预测的关联表时，运行 `python Affinity/build_review_table.py --output generated/aptadb_review`，它将回归预测与排除记录共同整理，保留数据来源对应关系。

<a id="mcts"></a>

## 8. MCTS 候选搜索

MCTS 使用独立的历史分类筛选网络，输入为初始适配体序列和目标蛋白的 ESM2 **第 36 层**特征。这里不能直接使用前面生成的第 33 层特征索引，也不能直接传入主模型的五折训练状态文件。

### 运行已有靶点

仓库包含 CD4、HIV-RT、Thrombin、MS2CoatProtein 的初始候选 CSV；另行准备匹配的筛选权重和蛋白特征。例如：

```bash
python MCTS/run.py \
  --protein-id CD4 \
  --checkpoint /data/egatrans_resources/mcts/best_model.pt \
  --protein-embedding /data/egatrans_resources/mcts/CD4.pt \
  --iterations 5000 \
  --num-expand 10 \
  --c-puct 0.5 \
  --seed 9 \
  --output generated/mcts_cd4 \
  --device cuda
```

### 搜索参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--seed` | 9 | 随机种子 |
| `--iterations` | 5,000 | 搜索迭代次数 |
| `--num-expand` | 10 | 节点扩展的候选数量 |
| `--c-puct` | 0.5 | 搜索中的探索系数 |
| `--eval-batch-size` | 32 | 候选评分 batch |
| `--min-len` / `--max-len` | 30 / 80 | 新生成序列的长度范围 |
| 替换 / 插入 / 删除概率 | 0.50 / 0.35 / 0.15 | 代码中的突变操作概率 |
| `--random-initialization` | 默认关闭 | 开启时从一条随机 45 nt 序列开始 |
| `--save-threshold` | 0.95 | 高分候选要求评分严格大于该值 |
| `--save-min-high-count` | 10 | 至少达到该高分数量才另写合格候选表 |

初始候选转为大写、U 转 T，并去除非 ATCG 字符；少于 30 nt 的序列被过滤。超过 80 nt 的已有初始序列不会自动截短，因此初始 CSV 应自行检查长度。默认值来自 `MCTS/config.json`，具体突变操作见搜索实现。这些是当前入口默认值，历史结果表未完整记录其原运行参数，不能据此宣称逐条恢复历史候选。

输出包括 `all_candidates.csv`、`top100.csv`，以及达到筛选条件时的 `qualified_top100.csv`。分数是筛选模型输出，不是实测 Kd。

### 使用新的靶蛋白

准备 FASTA，以及包含 `Aptamer_Sequence` 列的初始候选 CSV。FASTA 标识例如为 `MY_TARGET`：

```bash
python MCTS/compute_embeddings.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --fasta /data/egatrans_resources/mcts/new_target.fasta \
  --output generated/mcts_features \
  --device cuda

python MCTS/run.py \
  --protein-id MY_TARGET \
  --checkpoint /data/egatrans_resources/mcts/best_model.pt \
  --protein-embedding generated/mcts_features/MY_TARGET.pt \
  --initial-sequences /data/egatrans_resources/mcts/initial_candidates.csv \
  --output generated/mcts_newtarget \
  --allow-unverified-assets \
  --device cuda
```

`--protein-id` 与 FASTA 标识必须一致。新特征不匹配已登记的历史特征哈希，因此使用 `--allow-unverified-assets` 将其记录为新实验。

<a id="md"></a>

## 9. MD 模拟

### 9.1 候选和模拟输入

`SELEX/data/`、`SELEX/structures/` 提供五条候选 RNA 及相应预测结构，`structure_mapping.json` 记录候选身份与结构文件的对应关系。该目录没有完整的湿实验 SELEX 读段处理流程。

MD 运行需要 GROMACS 2025.1，以及下列已准备好的外部资源：

```text
/data/egatrans_resources/md/
├── systems/apt1/ ... apt5/
│   ├── em.gro
│   ├── mole.top
│   ├── index.ndx
│   └── *.itp
└── forcefield/amber99sb-ildn.ff/
```

这些是最小化后的体系和对应拓扑；`MD/run.py` 从该体系开始运行平衡和生产模拟，不自动完成前面的结构预测、溶剂化和体系构建。

### 9.2 模拟参数与运行

| 参数 | NVT 平衡 | NPT 平衡 | NVT 生产 |
|---|---|---|---|
| 时长 | 500 ps | 2 ns | 100 ns |
| 时间步长 | 1 fs | 1 fs | 2 fs |
| 步数 | 500,000 | 2,000,000 | 50,000,000 |
| 温度 | 310 K | 310 K | 310 K |
| 恒温器 | V-rescale | V-rescale | Nose–Hoover |
| 温度耦合时间 | 0.2 ps | 0.2 ps | 1.0 ps |
| 压力控制 | 无 | C-rescale，1 bar，耦合时间 0.5 ps | 无 |
| 静电 / 截断 | PME / 1.0 nm | PME / 1.0 nm | PME / 1.0 nm |
| 范德华截断 | 1.0 nm | 1.0 nm | 1.0 nm |
| 约束 | LINCS，h-bonds | LINCS，h-bonds | LINCS，h-bonds |

每个候选有三个重复，使用对应 MDP 中记录的初始速度种子；同一候选共享最小化起始结构。生产阶段是 **NVT**，轨迹保存间隔为 **100 ps**、日志与能量保存间隔为 10 ps，按有效参数计算。15 套参数位于 `MD/parameters/apt1/rep01/` 等目录。

先查看第一条候选、第一重复的运行命令：

```bash
python MD/run.py \
  --apt 1 --rep 1 \
  --resources /data/egatrans_resources/md \
  --output generated/md_apt1_rep01
```

正式执行时加上 `--execute`：

```bash
python MD/run.py \
  --apt 1 --rep 1 \
  --resources /data/egatrans_resources/md \
  --output generated/md_apt1_rep01 \
  --execute
```

改变 `--apt 1–5`、`--rep 1–3` 可运行其他体系。入口检查已有资源身份，并依次执行 NVT、NPT、生产模拟。

<a id="plotting"></a>

## 10. 绘图

### 10.1 已有预测与 MD 数值图

输入为仓库的预测 CSV 和 MD 数值表。运行以下命令生成汇总图：

```bash
python analysis/reproduce.py --output generated/summary_figures
```

输出包含分类 ROC、回归散点和 MD 能量/RMSD 图。仓库已保存 30,030 行 RMSD 和 3,030 帧能量数值，可用本节命令重新汇总和绘图。RNA RMSD 使用蛋白骨架拟合、统计全部 RNA 原子（含氢）；能量窗口为 79.9–100 ns，每个重复 202 帧：

```text
TOTAL_STP = VDWAALS + EEL + EPB + ENPOLAR + EDISPER
```

该能量汇总不含熵校正；误差条为三个重复均值之间的样本标准差。已有数值的复算不会重新执行轨迹拟合或 PB 计算，完整后处理仍需要外部轨迹和资源。

### 10.2 论文 Fig. 2–5

按论文 Fig 顺序绘图的文件如下。每个 Python 文件内部包含数据读取；迁移机器时修改顶部 `DATA_ROOT` 并准备相应数据，无需另加命令封装。

| 图 | Python 文件 | 主要输入，相对 `DATA_ROOT` |
|---|---|---|
| Fig. 2 回归 | `plotting/fig2_regression.py` | `regression_train_test_plot_20261015/plot_data.csv`、`regression_models_a4_20261015/aptatrans_pretrained_predictions.csv` |
| Fig. 3 消融 | `plotting/fig3_ablation.py` | `ablation_results_20261119/snapshot.json` |
| Fig. 4 SELEX | `plotting/fig4_selex.py` | `fig3_table3_20260919/revision_v2_fig3/source_data/` 中的序列、汇总、距离表 |
| Fig. 5 MD | `plotting/fig5_md.py` | `fig4_text_refined_20261120/`、`fig4_interface_focus_20261124/` 中的数值、结构和渲染资源 |

```bash
python plotting/fig2_regression.py
python plotting/fig3_ablation.py
python plotting/fig4_selex.py
python plotting/fig5_md.py
```

输出位于 `plotting/generated/fig2/` 至 `fig5/`，包含 PNG/PDF/SVG。上述排版图依赖原始外部输入快照，未自动替换为修订稿全部最新实验；出图后需核对数据版本。当前没有自动绘制 Fig. 1 模型示意图的脚本。

## 参数索引与资源状态

| 需要查看的设置 | 文件 |
|---|---|
| ESM 模型、层号、特征维度 | `embedding/config.json` |
| 实际网络结构 | 各任务 `model.py` 的 `backbone()` |
| 全数据预训练 | `pretrain_data/config.json`、`engine.py` |
| 分类与回归训练 | 各任务 `configs/downstream.json`、`training.py` |
| 预训练来源及 mask | 各任务 `configs/pretraining_profile.json` |
| 分类增强和总损失 | `interaction/augmentation.py`、`epoch.py`、`losses.py` |
| 回归损失 | `Affinity/training.py`、`losses.py` |
| 学习率调度 | 各任务 `utils.py` 的 `scheduler()` |
| MCTS | `MCTS/config.json` 与搜索实现 |
| MD | `MD/parameters/` 下的 `.mdp` 文件 |

本仓库训练入口读取研究配置；目前没有 `--lr`、`--epochs` 等训练参数开关。表格说明的是参考实验实际设置。进行新的超参数实验需要同步修改配置或实现及其输入校验记录；仅增加一个未实现的命令行参数不会生效。

当前可以直接克隆运行的是已有预测和 MD 数值的分析。模型训练和预测需另备前述外部资源。完整重建历史分类 pre50 的训练入口、完整预训练原始数据、当前主表 CI 与最终输入的连接，以及完整结构/MD 后处理资源尚未全部纳入公开仓库。本说明没有把这些缺口写成已经完成的步骤。重新训练还会受硬件和数值环境影响，不能仅凭相同参数保证逐位恢复历史权重。

文档核对日期：2026-11-28。分类与回归参考权重身份见 `results/metadata/pretraining_profiles.json`；文件组织和章节写法参考 [VideoMD](https://github.com/lmqfly/VideoMD)、[RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) 和 [scGPT](https://github.com/bowang-lab/scGPT)。
