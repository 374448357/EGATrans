# 最终预测结果

[English](README.md)

`predictions/`保存分类2900条、回归514条最终预测的CSV和Excel；回归Excel另列79条排除记录。`revised_pretrained_metrics.csv`给出报告的均值与置信区间，`paper_excel_reinference_comparison.csv`给出与已有核对结果的对应值。

`metadata/`仅保留模型/指标映射、任务预训练身份、模型哈希；回归目标还原参数在`Affinity/data/target_transforms/`。模型权重不在Git中。分类使用白蛋白子集pre50，回归使用全数据pre10，两者不可互换。
