# 已有预测的统计

[English](README.md)

主流程用`evaluate.sh predictions`调用既有四指标及完整五折均值/样本SD，或`evaluate.sh tables`调用原表1/2蛋白簇配对bootstrap；均支持`--help`并要求新输出目录。详见[统计说明](tables/README_ZH.md)。

旧`reproduce.py`同时含绘图/MD汇总，保留但主评估脚本不调用；画图、SELEX和MD本轮单独在发布目录之外整理。
