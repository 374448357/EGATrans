# CIF转换和FoldX扫描

[English](README.md)

直接运行`run.py`并指定路径；CIF转换调用`cif2pdb.py`。FoldX程序和辅助资源需另行准备。

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input "$CIF" --output "$NEW_PDB"
python pretrain_data/structure_tools/run.py rna-scan \
  --input "$NEW_PDB" --foldx "$FOLDX" --foldx-workdir "$FOLDX_RESOURCES" \
  --output "$NEW_SCAN_DIR" --output-prefix 0 --dry-run
```

去掉`--dry-run`才执行RNAScan，已有输出会报错避免覆盖。该入口不生成Chai结构；能量标签提取见`pretrain_data/prepare.py`。
