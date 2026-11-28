# MCTS 适配体序列搜索

[English](README.md) · [环境与路径](../README_ZH.md)

源码来自 `NAMatch/experment/screen/mcts_screening.py`，是你们注意力模型的历史筛选实现。`core.py` 保留搜索算法，`model.py` 保留对应模型，`encoding.py` 保留输入编码，运行所需定义均在这些文件中。

**此模块使用 layer36 特征与历史不做 padding mask 的模型；主分类/回归流程使用 layer33 和另一套权重。两者不能混用。** `config.json` 固定已找回权重及4个蛋白特征的校验和。默认拒绝错配；只有有意使用新特征/新权重开展新实验时才传 `--allow-unverified-assets`，运行记录会注明差异。

## 直接运行

在仓库根目录设置三个外部路径：

```bash
export MCTS_CHECKPOINT=/实际路径/screening/best_model.pt
export MCTS_EMBEDDINGS=/实际路径/layer36_embeddings
export OUT=/实际路径/new_runs

python MCTS/run.py --protein-id CD4 --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$MCTS_EMBEDDINGS/CD4.pt" --output "$OUT/cd4" --dry-run

# 正式搜索请使用已分配的 GPU；输出目录必须不存在。
python MCTS/run.py --protein-id CD4 --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$MCTS_EMBEDDINGS/CD4.pt" --output "$OUT/cd4" --device cuda
```

小规模 CPU 检查可加 `--iterations 1 --num-expand 2 --device cpu`。直接运行 `python MCTS/run.py ...`。每次明确指定一个蛋白，消除了旧脚本循环最后无条件 `break` 的问题。

## 输入

- 权重：原始 `state_dict`，模型参数为 d_model256、8 heads、两路各3层 encoder、2560维蛋白输入、6通道适配体输入、单输出。
- 蛋白特征：`.pt` 字典，`label` 必须与 `--protein-id` 一致，`representations[36]` 为有限的 `[L,2560]` 张量，1≤L≤1700。
- 初始序列：CSV 的 `Aptamer_Sequence` 列。已带入 CD4、HIV-RT、Thrombin、MS2CoatProtein 四份输入。表中已有概率不参与搜索，初始序列重新评分。
- 新蛋白可用 `--initial-sequences` 指定初始表；明确使用随机45碱基起点时传 `--random-initialization`，缺文件不会悄悄改成随机初始化。

新蛋白的 layer36 特征生成入口：

```bash
python MCTS/compute_embeddings.py --model "$ESM_MODEL" --fasta "$PROTEIN_FASTA" \
  --output "$OUT/new_layer36" --device cuda
```

需要 `requirements-model.txt` 的依赖、ESM2 t36/3B及contact-regression配套文件，hash见 `embedding/config.json`。FASTA 标识成为蛋白名和文件名；长度限定1–1022残基，超过会报错，不静默截断。该入口输出 layer36 格式，不覆盖主流程 layer33 提取器；重新计算不保证与历史缓存逐字节一致。

例如 FASTA 中的蛋白名为 `my_target`，将刚生成的特征直接交给搜索：

```bash
python MCTS/run.py --protein-id my_target --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$OUT/new_layer36/my_target.pt" \
  --initial-sequences /data/my_target_seeds.csv --allow-unverified-assets \
  --output "$OUT/my_target_search" --device cuda
```

初始 CSV 需有 `Aptamer_Sequence` 列。新靶点的特征与历史校验和不同，因此这里需要 `--allow-unverified-assets`。

## 参数与输出

默认搜索 seed9（权重目录的42不是搜索种子）、5000次迭代、每次10个子节点、UCT常数0.5、长度30–80、batch32。替换/插入/删除概率为0.50/0.35/0.15。保留原始 U→T、去除非ATCG、过滤短序列、保持初始顺序的处理。原本超过80的初始序列不截断，30–80约束适用于新突变；原始重复行也保留。旧模型不屏蔽padding，改变评分batch大小可能改变分数。

| 输出文件 | 含义 |
|---|---|
| `all_candidates.csv` | 所有去重候选及模型分数，降序排列 |
| `top100.csv` | 前100条，无论是否满足筛选条件均保留，方便核查 |
| `qualified_top100.csv` | 前100条中至少10条分数严格大于0.95时才保存，沿用原条件 |
| `run.json` | 输入hash、参数、环境、最佳序列和筛选条件是否达到 |

分数是模型输出，不是实测亲和力或已校准的成功率。`reference/` 保存找回的旧结果，缺少完整运行参数记录，不声称本次已复现，也不直接认定其对应哪张论文图。


权重hash对应本次在原脚本引用路径找到的文件；没有旧运行清单能证明它就是每份历史结果生成时使用的同一版权重。
