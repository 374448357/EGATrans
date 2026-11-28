# 串联代码示例

[English](README.md)

根目录执行`python egatrans_pipeline.py analysis --output generated/analysis`只做CPU复算；classification-predict/regression-predict只推理指定折，不自动预训练或计算特征。

Slurm示例必须手动设置本地分区/账号和脚本要求的环境变量，每折一个作业一张GPU。回归改用Affinity/run.py入口。例子不会自动提交，也不会重新划分数据或改训练参数。
