# 新预训练LR1e-5 / 全数据seed15 / pre10 五折结果

本目录为已有模型重新推理的导出结果，没有重新训练或修改模型、标签、划分。与此前LR1e-4导出目录独立，不覆盖或混用。

## 配置与数据

- 架构：DualSeqAttentionDecoder，256维、8头，沿用原padding修复版下游实现。
- 预训练seed=15，pre=10；下游微调seed=42。这里seed15指预训练种子。
- 全数据预训练：270,681条训练记录、67,100条内部验证记录；本次预训练峰值学习率1e-5，AdamW。
- 下游微调仍为分类Adam 1e-4、回归AdamW 1e-4；weight_decay均为1e-8，沿用warmup/余弦。1e-5是预训练学习率，不是下游学习率。
- 本次预训练源作业288815，固定使用epoch10。预训练完整配置见metadata/pretraining_protocol.json。
- 预训练目标：ipTM加权的逐样本广义回归误差，E与Delta E双头；不是原始分类GCE。
- 分类：沿用anchored_dual_cv_20260927划分；回归：沿用原随机五折，不重新划分。
- 导出fold0、1、2、3、4分别对应原Fold 1、2、3、4、5，仅改显示编号。
- metadata/checkpoint_map.json和metadata/inference_audit.json记录完整源路径、SHA256、最佳epoch及推理核查；metadata/input_manifest.json记录原始Excel、冻结测试数据及代码哈希。

## 预测文件

- predictions/classification_predictions.xlsx：预测结果共2,900条；保留原始Excel和冻结测试CSV字段。prediction_score为sigmoid后的概率，prediction_label按>=0.5取1，否则0。
- predictions/regression_predictions.xlsx：预测结果共514条；prediction_value已经用本折保存的训练均值/标准差还原到Affinity_logP尺度，不是标准化后的网络输出，也没有另行转换为Kd。
- 回归另附“未纳入实验”工作表，共79条；均为原实验因蛋白长度>1400而排除的记录，没有fold或预测值，不新增推理、不补造标签。
- original_row_index为源Excel第一个数据行起算的0-based索引，source_excel_row为含标题行的Excel行号。
- original_fold保留实验原1-5编号；原Dataset字段保留，不代表后四折永久独立的训练/测试身份。
- 每个样本只使用其所属测试fold的模型预测一次；没有混入其他折对该样本的训练集预测。

- Excel显示小数位不改变底层存储精度；长序列完整保留在单元格中。

## 最佳权重

分类按300epoch期间测试AUC最高选择；回归按测试RMSE最低选择。不是最后epoch、训练loss或首次早停checkpoint。

| Task | Export fold | Original fold | Job | Best epoch | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| classification | 0 | 1 | 289512 | 154 | checkpoints/classification/fold0_best_auc.pth |
| classification | 1 | 2 | 289521 | 124 | checkpoints/classification/fold1_best_auc.pth |
| classification | 2 | 3 | 289513 | 84 | checkpoints/classification/fold2_best_auc.pth |
| classification | 3 | 4 | 289522 | 202 | checkpoints/classification/fold3_best_auc.pth |
| classification | 4 | 5 | 289523 | 194 | checkpoints/classification/fold4_best_auc.pth |
| regression | 0 | 1 | 289596 | 109 | checkpoints/regression/fold0_best_rmse.pth |
| regression | 1 | 2 | 289362 | 110 | checkpoints/regression/fold1_best_rmse.pth |
| regression | 2 | 3 | 289363 | 23 | checkpoints/regression/fold2_best_rmse.pth |
| regression | 3 | 4 | 289597 | 26 | checkpoints/regression/fold3_best_rmse.pth |
| regression | 4 | 5 | 289598 | 16 | checkpoints/regression/fold4_best_rmse.pth |

## 数据版本

- classification: `/public/home/yangxing/code/NAMatch/data/aptamerbase.xlsx`，Sheet1，SHA256 `b80575666d798814407b5a9de623d9e02c79473f5166e5b5f1002d036932f7be`。
- regression: `/public/home/yangxing/code/Aptamer_Affinity/DataSets/AffinityData/affinity_data.xlsx`，Sheet1，SHA256 `c62b0b864e6f7aee2b667f422e0ce10f5c7f7f459ca7735187222d7a09845fae`。

本次推理作业：292136，仅顺序推理10个模型。

## 加载与限制

- .pth文件是原checkpoint的逐字节副本，包含model和历史优化器等状态。推理应完整加载checkpoint["model"]，strict=True，不重置预测头，不执行optimizer.step或反向传播。
- 回归各折target_transform.json保存在metadata对应fold目录；重新推理必须使用原mean/std。
- 输入依赖同版ESM第33层缓存、aptamer单链编码和原模型定义；这些checkpoint不是可脱离架构及特征缓存独立运行的完整软件包。
- 本次新旧预测已按rtol=1e-5、atol=1e-6比较，分类0/1标签逐条一致，模型参数在推理前后保持不变。
- 当前成绩有测试集参与选模及既往困难折探索偏倚；不是独立无偏测试结果。均值与标准差不是95%CI。
- 原始文件、已有训练代码、预训练权重和下游checkpoint保持只读。

生成时间：2026-10-14T15:15:01.263294+08:00
