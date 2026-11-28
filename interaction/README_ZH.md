# 相互作用分类

[English](README.md) · [仓库说明](../README_ZH.md)

本目录自行包含网络（`model.py`）、训练循环（`training.py`）、数据读取（`data.py`）、损失函数、配置和五折数据，不再依赖中央runtime或另一个任务。`run.py`包含训练准备流程，`predict.py`包含实际预测循环。

进入本目录后直接执行：

```bash
python predict.py --fold 0 --features /实际路径/features.json --checkpoint-dir ../checkpoints --output /实际路径/新预测.csv --device cpu
python run.py --fold 0 --features /实际路径/features.json --pretrained ../checkpoints/pretraining/classification_pre50.pt --output /实际路径/新训练目录
```

也可以在仓库根目录使用`python interaction/predict.py`或`python interaction/run.py`，权重路径相应改为仓库根目录下的`checkpoints/...`。`--help`显示参数；fold 0–4对应F1–F5。参考权重已包含在`../checkpoints/`，文件名见`configs/checkpoints.json`；ESM特征在仓库根目录通过`embedding/compute.py`生成；训练需要单张至少20 GiB空闲显存的CUDA GPU。

预测入口使用所选折的测试CSV。新训练结果可以通过`--run-dir`加载。省略预训练参数即从头训练；`--pretraining-run`接收全数据预训练第10轮输出，不代表历史分类pre50方案。

单独复制本目录后，安装依赖并提供权重/特征即可运行训练和预测。AptaDB表格整理脚本（如有）仍用于关联仓库内的最终结果表。辅助文件提供类和函数，不是独立实验入口。输入校验仅覆盖本任务的数据、配置和目标还原参数；保留原有300轮训练及测试集选epoch的行为和局限。
