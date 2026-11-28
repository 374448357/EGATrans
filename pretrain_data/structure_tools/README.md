# Original structure and pseudo-label preparation tools

[中文](README_ZH.md)

These four files are byte-preserved from the previous EGATrans repository: `cif2pdb.py`, `pdb_muta.py`, `analysis.py`, `analysis_test.py`. They document CIF conversion, FoldX RNA scanning and historical pseudo-label extraction. They do not include concrete pretraining data, FoldX binaries, AF weights or generated structures.

They are provenance source, not the portable neural-pretraining entry point. Some historical author paths and draft routines remain. Do not run the old scripts unchanged on a new machine or treat `analysis_test.py` as a validated experiment. Start with `../README.md` for the fixed neural-pretraining recipe. Exact upstream structural generation still requires external inputs and licensed tools.

## Portable entry / 可移植入口

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input "$CIF" --output "$NEW_PDB"
python pretrain_data/structure_tools/run.py rna-scan \
  --input "$NEW_PDB" --foldx "$FOLDX" --foldx-workdir "$FOLDX_RESOURCES" \
  --output "$NEW_SCAN_DIR" --output-prefix 0 --dry-run
```

`run.py` requires explicit input/output/FoldX paths, refuses existing output, and processes one structure without consuming all CPUs by default. Remove `--dry-run` to execute RNAScan with the original complexWithRNA flags; it records command.json/foldx.log and propagates command failure. CIF conversion reuses cif_to_pdb without coordinate alteration or inferred RNA-chain assignment. This entry does not generate Chai structures or invoke draft pseudo-label functions. The four historical files remain byte-preserved; the portable path handling is in run.py.
