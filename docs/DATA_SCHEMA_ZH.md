# 输入输出字段

[English](DATA_SCHEMA.md)

Sequence是aptamer单链，Protein_seq为蛋白序列。y是冻结标签：分类0/1，回归Affinity_logP。不会重新生成标签。原Affinity字符串和单位在AptaDB快照中，不把所有测量都擅自解释成直接Kd。

original_row_index/source_row是原表0起算数据行；source_excel_row包含表头。公开预测fold0–4对应原F1–F5；冻结CSV原编号未改变。Dataset/Original_Dataset/anchor_group只保留历史划分信息。

prediction_score为sigmoid概率；prediction_label按>=0.5；prediction_value是用该折训练均值/SD逆变换后的logP值。selected_epoch是下游训练轮次。

embedding_key为完整大写蛋白的SHA256；其他key沿用原匹配身份。原始表不唯一匹配时，保留所有source_ids/source_rows/source_affinity_texts和status，不任意挑一条。

MD时间ns，RMSD单位Å，能量kcal/mol。TOTAL_STP不含熵项；replicate代表独立初速度重复。Excel保留原字段，另有不依赖Excel的CSV。

## `interaction/data/splits/classification_test_1.csv`

`original_row_index`, `Original_Dataset`, `ID`, `Class label`, `Aptamer_ID`, `Sequence`, `Target_ID`, `Protein_seq`, `y`, `fold`, `protein_key`, `aptamer_key`, `pair_key`, `embedding_key`, `anchor_group`

## `Affinity/data/splits/regression_test_1.csv`

`Affinity_logP`, `Sequence`, `TargetID`, `Apta_index`, `Protein_seq`, `original_row_index`, `fold`, `protein_key`, `aptamer_key`, `pair_key`, `y`, `embedding_key`

## `interaction/results/predictions.csv`

`original_row_index`, `fold`, `prediction_score`, `prediction_label`, `selected_epoch`, `Dataset`, `ID`, `Class label`, `Aptamer_ID`, `DNA/RNA sequence`, `Target_ID`, `Protein sequence`, `Original_Dataset`, `Sequence`, `Protein_seq`, `y`, `protein_key`, `aptamer_key`, `pair_key`, `embedding_key`, `anchor_group`, `original_fold`, `source_excel_row`

## `Affinity/results/predictions.csv`

`original_row_index`, `fold`, `prediction_value`, `selected_epoch`, `Affinity_logP`, `Sequence`, `TargetID`, `Apta_index`, `Protein_seq`, `protein_key`, `aptamer_key`, `pair_key`, `y`, `embedding_key`, `original_fold`, `source_excel_row`

## `Affinity/data/aptadb/extracted_values.csv`

`source_row`, `Index`, `Apta_index`, `TargetID`, `Sequence`, `Target chemistry`, `Binding Conditions/Buffer`, `Reference(pubmed ID)`, `Affinity`, `Affinity_logP`, `source_url`

## `Affinity/data/aptadb/processed_to_raw_mapping.csv`

`original_row_index`, `Apta_index`, `TargetID`, `Affinity_logP`, `raw_match_count`, `source_rows`, `source_ids`, `source_affinity_texts`, `status`, `label_matches_any_saved_raw_value`

## `SELEX/data/initial_sequences.csv`

`candidate`, `initial_RNA_sequence`, `file`, `chain`, `sequence`, `sha256`, `mapping_evidence`

## `embedding/proteins.csv`

`embedding_key`, `Protein_seq`, `length`
