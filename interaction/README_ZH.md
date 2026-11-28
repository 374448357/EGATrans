# 分类

[English](README.md) · [主流程](../README_ZH.md)

`data/`保留原表与train/test五折；命令fold0–4对应F1–F5。`run.py`调用共享`runtime/fit.py`和原训练函数；`predict.py`严格加载整个已训练checkpoint，不重新初始化任务头。

```bash
bash scripts/train.sh classification --help
bash scripts/predict.sh classification --help
bash scripts/evaluate.sh predictions --help
```

从仓库根目录调用，特征/输出用外部路径。训练可指定固定参考权重`--pretrained`、新预训练目录`--pretraining-run`，或都不传从零训练；预测选Full/No-PT权重目录或完整训练输出`--run-dir`。已有`results/`预测保持原样；字段与资源见主README链接。
