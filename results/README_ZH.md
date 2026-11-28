# 最终预训练模型预测结果

[English](README.md)

`predictions/`统一保存分类、回归的最终Excel和对应CSV。分类为白蛋白子集seed15/pre50，共2900条；回归为全数据seed15/LR1e-5/pre10，共514条，Excel另保留79条未纳入记录。

两份预训练权重和十份下游微调权重均保留在服务器，本次不提交Git；`metadata/`保留模型身份和哈希。已用这些权重全量重新推理，核对Excel、所选epoch及论文两行预训练结果；8项均值及全部95%CI在论文三位小数下全部一致。核对说明见`PRETRAINED_FULL_VERIFICATION_ZH.md`，逐指标表见`paper_excel_reinference_comparison.csv`。

`metadata/`保存模型哈希、原始作业/配置、回归目标逆变换及全量推理核查。任务目录原CSV与这里对应CSV字节一致；本次打包没有修改预测数值或标签。

`metadata/workbook_build.json`是历史pre10表格生成记录；当前最终结果以`metadata/full_reinference_audit.json`和`paper_excel_reinference_comparison.csv`为准。当前模型身份见`metadata/pretraining_profiles.json`和`metadata/checkpoint_map.json`。
