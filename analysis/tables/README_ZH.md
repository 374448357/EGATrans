Historical table inputs (2026-11-03). These retain the old full-data pre10 classification and original-recipe No-PT, not the revised manuscript table. See ../../results/REVISED_MODEL_AUDIT.md for the current model correspondence.

# 表1/2已有统计

[English](README.md)

`run.py`来自既有`table12_paired_ci_20261103/statistics.py`，仅增加输出目录参数。85份预测原样保留（分类9组×5折，回归8组×5折）；`input_inventory.json`记录文件/阈值/hash/已有作业来源，`source_table_snapshot.json`是旧表核查基准，`reference/`原样保存旧统计，不是本次重算。

```bash
bash scripts/evaluate.sh tables --output "$OUT/tables12"
```

保留五折指标等权均值、ddof=1样本SD；精确蛋白序列簇跨折共享、各方法配对重采样，5000个有效bootstrap，固定seed20261103/20261104，2.5/97.5百分位95%CI。无定义抽样统一拒绝并记录。保留15项主要AUC/RMSE比较的辅助Bonferroni区间及原阈值（PPAI0.44，其余按登记），不新调阈值。原计划见`PLAN_ZH.md`。

此CI仅条件于固定已选模型/预测，不包括重新训练或划分波动，不能消除测试选模及探索偏倚。FoldX文稿单行缺逐样本预测，不补造CI。新预测用`evaluate.sh predictions`；不暗中替换固定主表输入，也不绘图或运行模型。
