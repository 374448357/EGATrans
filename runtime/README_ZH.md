# 共享运行层

[English](README.md)

core是实际研究代码副本，仅model.py历史支持代码的导入位置做了路径调整，差异有登记。bridge负责外部特征索引/设备与文件哈希；predict完整加载已训练模型；fit用显式工作目录调用冻结下游函数，不管理队列或提交作业。

请走interaction/Affinity薄入口，不直接运行旧core/train.py命令行。该原文件还保留另一套MSE预训练函数，不是本包pretrain_data的广义误差预训练，不能混用。保留原文件是为溯源。

训练仍需CUDA；推理通过输入输出适配支持CPU。硬件、库和特征重算可能带来差异，须对照已附预测验证。
