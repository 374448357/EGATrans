# 原结构与伪标签准备代码

[English](README.md)

保留旧EGATrans中的四个原文件：CIF转换、FoldX RNA扫描、历史伪标签提取及草稿检查代码。没有附具体预训练数据、FoldX程序、AF权重或生成结构。

这些文件保持原字节用于溯源，部分仍有作者路径和草稿函数，不应原样当作新机器可运行的入口，也不把analysis_test.py称为验证通过的实验。神经预训练入口及精确输入要求见上一级说明；结构生成仍需外部输入及相关工具。

## Portable entry / 可移植入口

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input "$CIF" --output "$NEW_PDB"
python pretrain_data/structure_tools/run.py rna-scan \
  --input "$NEW_PDB" --foldx "$FOLDX" --foldx-workdir "$FOLDX_RESOURCES" \
  --output "$NEW_SCAN_DIR" --output-prefix 0 --dry-run
```

`run.py`要求明确输入/输出和FoldX路径，拒绝覆盖已有输出；每次处理一个结构，不默认占用所有CPU。去掉rna-scan的`--dry-run`才会调用FoldX，沿用RNAScan及complexWithRNA参数，写入command.json和foldx.log，非零返回码报错。CIF转换沿用原有cif_to_pdb函数；不改变坐标、不猜测RNA链。此入口不生成Chai结构，也不调用旧analysis_test/带错误零值逻辑的草稿标签函数。历史4个文件仍按原字节保留，新的路径配置只在run.py。
