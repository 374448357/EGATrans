# 资源与待补项

[English](AVAILABILITY.md)

| 资源 | 位置／获取方式 |
|---|---|
| 下游输入/划分 | `interaction/data/`、`Affinity/data/`；原标签和行标识保留，字段见`DATA_SCHEMA_ZH.md`。 |
| AptaDB到预测的关联表 | `Affinity/results/aptadb_values_with_egatrans_predictions.csv`：593条处理记录，514条测试预测、79条排除；588条唯一映射、2条歧义、3条未解析。已有审计为同目录`aptadb_table_audit.json`，保留所有原始候选。 |
| AptaDB提取来源 | `Affinity/data/aptadb/`快照/来源URL；`Affinity/build_review_table.py`连接已有记录和预测；未重新验证网页采集，不覆盖快照。 |
| 预训练数据 | 不公开具体突变表、Chai结构/输入、Raw/Dif、ipTM及原基准排除记录；字段/路径树见`pretrain_data/README_ZH.md`，公开权限和地址待补。 |
| ESM与embedding | 从[官方ESM](https://github.com/facebookresearch/esm)获取t36/3B及contact-regression配套权重；`embedding/config.json`登记hash，用`features.sh`计算，不提交pt缓存。 |
| 预训练参考权重 | 分类为白蛋白子集seed15/pre50，回归为全数据seed15/LR1e-5/pre10。两份实际文件保留在本地，本次不加入Git；hash见`results/metadata/release_weights.json`。 |
| Full下游权重 | `configs/checkpoints.json`登记10个折模型，目标尺度在`results/metadata/`，实际权重文件本次不加入Git；使用时须在本地按classification/和regression/目录及映射文件名准备。 |
| No-PT下游权重 | `configs/checkpoints_no_pt.json`及`results/metadata/no_pt_source_records.json`登记名字/epoch/hash/作业；单独外部根目录，公共地址待补。 |
| 已有预测/统计 | `interaction/results/`、`Affinity/results/`、`results/predictions/`、`analysis/tables/inputs/`与`reference/`，原样保存。 |

需要作者补齐：权重持久下载地址、清单/hash和归档DOI；项目/第三方/数据发布许可（本次不擅自授予许可证）；5条AptaDB原始映射及疑似LOD当Kd旧记录的测量含义；文稿分类GCE公式与连续广义误差的对应；原序列到结构/能量的完整调用；FoldX逐样本比较结果；经过验证的环境锁定文件。两份预训练及十份微调权重均保留在服务器，本次Git提交仅包含其身份、哈希和已有预测；历史全量推理报告使用的是本地权重，不代表Git包含模型。没有修正标签、论文MD值或旧消融版本。

第三方来源：ESM用于蛋白特征；[AptaTrans](https://github.com/PNUMLB/AptaTrans)、[CoPRA](https://github.com/hanrthu/CoPRA)本轮只参考README/运行说明组织，不引入其方法或参数。历史源码和许可头保留。

审稿原文要求AptaDB精确值/预测、必要输入、glue code、模块运行说明、统计不确定性及代码归档。已有材料通过关联表、sh入口、字段说明、原统计实现和checkpoint清单连接；上列资源与科学来源缺口仍待补，不以仓库整理代替端到端复现。

MCTS已补入历史筛选代码、4个初始表与对应历史结果；权重和layer36特征的hash见`MCTS/config.json`，公共下载地址仍待补。可移植CIF/FoldX入口已补入，但完整原始序列到Chai结构/能量的重建仍依赖外部工具和输入。环境约束记录了服务器实测主要版本，仍需独立完整安装验证。
