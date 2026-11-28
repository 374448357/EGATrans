# CIF conversion and FoldX scanning

[中文](README_ZH.md)

Use `run.py` with explicit paths; CIF conversion calls `cif2pdb.py`. FoldX and its auxiliary resources must be supplied separately.

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input "$CIF" --output "$NEW_PDB"
python pretrain_data/structure_tools/run.py rna-scan \
  --input "$NEW_PDB" --foldx "$FOLDX" --foldx-workdir "$FOLDX_RESOURCES" \
  --output "$NEW_SCAN_DIR" --output-prefix 0 --dry-run
```

Remove `--dry-run` to run RNAScan. Existing outputs are refused. This entry does not generate Chai structures; energy-label extraction is in `pretrain_data/prepare.py`.
