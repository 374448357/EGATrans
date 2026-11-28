# 原始代码位置与溯源

[English](SOURCES.md)

| Purpose | Original location (read-only) | Release snapshot |
|---|---|---|
| Current downstream training | /public/home/yangxing/code/Aptamer_Affinity/review/gce_pre10_three_seed_cv_20261011/train.py | provenance/original/downstream/train.py |
| Current model, masking and shared helpers | /public/home/yangxing/code/Aptamer_Affinity/review/gce_pre10_three_seed_cv_20261011/ | provenance/original/downstream/ |
| Seed15 low-LR pretraining entry | /public/home/yangxing/code/Aptamer_Affinity/review/gce_seed15_lr_pre20_20261011/pretrain_run.py | provenance/original/pretraining/gce_seed15_lr_pre20_20261011/pretrain_run.py |
| Accelerated pretraining implementation | /public/home/yangxing/code/Aptamer_Affinity/review/attention_gce_speed_20261002/ | provenance/original/pretraining/attention_gce_speed_20261002/ |
| Input caching and pretraining model | /public/home/yangxing/code/Aptamer_Affinity/review/attention_gce_cached_20261002/ | provenance/original/pretraining/attention_gce_cached_20261002/ |
| Original feature extractor | /public/home/yangxing/code/Aptamer_Affinity/review/confidence_gce_pretraining_20260916/extract.py | provenance/original/embedding/extract.py |
| Original AptaDB collection/conversion | /public/home/yangxing/code/Aptamer_Affinity/Aptamer_Data/ | provenance/original/aptadb/ |
| Recorded MD repetitions | /public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/ | provenance/original/MD/ |
| Previously assembled public layout, not current result implementation | /public/home/yangxing/code/EGATrans/ | Previous worktree retained in external backup; now this GitHub-ready tree |


实际产出结果的研究来源目录保持只读。旧EGATrans工作目录先整体移到仓库外备份，再放入当前代码；.git历史和remote保留。remote_sources/local_sources记录逐文件原始路径、SHA256和大小；provenance/original保存字节副本，便携入口与原副本分开。原EGATrans只是布局参考，其9月旧模型不能当成本次结果的实现。

路径/设备适配、显式输入与checkpoint索引、CLI、数值绘图、MD命令包装为新增部分。模型、学习权重、数据标签、划分、loss、调度和选模口径保持原状。预训练核心函数体与原文件逐段核对，不拿另一套MSE函数替代。

MCTS源码来自`/public/home/yangxing/code/NAMatch/experment/screen/mcts_screening.py`，对应模型来自`module/test_model.py`，编码来自`DataSet/data.py`，种子设置来自`utils.py`。完整源码逐字节归档在`provenance/original/mcts/`，复制记录纳入`remote_sources.json`；可运行定义提取到`MCTS/`，checks/test_mcts.py核查AST一致性。历史模型及结果不直接等同当前主流程或最终论文版本。
