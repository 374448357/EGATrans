# 预训练

[English](README.md) · [主流程命令](../README_ZH.md)

`prepare.py`来自原全数据`build_data.py`，仅把路径改为参数，并把特征计算交给已有独立入口。`labels.py`是原始Raw/Dif严格解析器。保留配对mutant/WT差值、同parent/序列聚合、parent内min-max、原ipTM权重、下游精确pair排除及seed3连通parent分组划分，不生成新结构、能量或实验标签。

需要外部输入：

- `--source`：原`muta_data_1700.csv`，448928行；字段`TargetID/Apta_index/Protein_seq/inplaced_Sequence/inplaced_energy`。
- `--benchmark-records`：原`classification_records.csv`、`regression_records.csv`，含`Protein_seq/Sequence`；它们定义排除范围，不能随意用新划分拼表替代。
- `--chai-root`：`chai1_in/{Apta_index}_{TargetID}`两条FASTA（蛋白、RNA）；对应`outputs/{Apta_index}_{TargetID}/0/`下`pred.pdb`、`Raw_0_pred.model_idx_0.fxout`、`Dif_0_pred.model_idx_0.fxout`；该parent目录下`scores.model_idx_0.npz`含`iptm`。

输出`inputs/`中的train/validation、normalization、配对及排除证据，以及`data_audit.json`、`DATA_READY`和用于特征提取的`proteins.csv`。具体预训练数据不公开。缺文件或映射歧义会报错；本入口不替代完整Chai/FoldX生成流程。`structure_tools/`保留原工具，但从原始序列到结构/能量的完整可移植调用及发布许可仍需补充确认。

`run.py`读取上述train/validation和外部特征索引；必需字段`Sequence/embedding_key/y_delta/y_E/weight`，固定270681/67100行。配置活动字段为`pretrain_data/config.json`中的`pretraining`、`execution`：seed15、峰值1e-5、实际20epoch、原300epoch调度/30epoch warmup、有效batch32/micro4、每轮保存、每10轮评估。历史描述字段保留，不代表额外启动旧seed计划。

保存完整模型/优化器/调度器/RNG、ready、history、内部评估与初始化记录。下游`--pretraining-run`核对新运行完整epoch10及配置/哈希，`--pretrained`则核对历史参考权重哈希，二者调用同一迁移实现。

损失是逐样本`[(1+平方误差)^0.7-1]/0.7`后ipTM加权及双头/样本均值，不是分类GCE。目标为相对结构能量代理，非实验结合亲和力。保留历史padding处理，不以loss下降证明迁移有效。
