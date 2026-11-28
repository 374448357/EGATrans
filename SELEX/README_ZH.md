# 初始单链序列及AF第0构象

[English](README.md)

提供5条MD前RNA候选的CSV/FASTA，以及原始AF model0 CIF。这里初始是MD之前，不是实验筛选第0轮；model0是输出索引，不据此声称置信度最高。

structure_mapping已按原MD RNA拓扑核对序列一致；apt2对应fold_7_model_0.cif，不能凭文件名排序映射。本轮未重新设计序列或预测结构。

读取序列表和对应CIF即可检查输入。模拟使用MD入口及仓库外最小化体系。原AF调用/版本/种子未完整恢复，不承诺重新预测得到完全相同坐标。

不把完整候选池、embedding缓存和大型筛选表放入Git；本小节不冒称复现全部湿实验测序处理或全部历史筛选过程。
