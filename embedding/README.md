# Embedding calculation

[中文](README_ZH.md)

The released model consumes **protein ESM2 residue representations and aptamer six-channel one-hot inputs**. It does not use an RNA embedding checkpoint. Token mapping is A1/T2/C3/G4/U5/unknown0; padding is handled by explicit downstream masks. Do not silently convert T to U in these frozen inputs.

`proteins.csv` lists the283 unique downstream proteins, keyed by SHA256 of the full uppercase sequence. `config.json` pins `esm2_t36_3B_UR50D`, representation **layer33**, width2560, float32/eval, max1022 residues. BOS/EOS are excluded. Long proteins are truncated at1022 in the historical extractor; the full sequence still determines the key. This is distinct from the regression table's1400-residue inclusion rule.

Obtain the exact pretrained ESM model and companion contact-regression file using the [official ESM repository](https://github.com/facebookresearch/esm). Place them together with their original names. `config.json` contains both required SHA256 values. We distribute neither these large upstream weights nor generated feature`.pt` files.

```bash
python -m pip install -r requirements-model.txt
python embedding/compute.py --model /models/esm2_t36_3B_UR50D.pt --output /work/features --device cuda
```

The program processes one protein at a time, without gradients or mixed precision, using the historical extractor's layer/slicing. It writes per-protein tensors and relative-path`features.json` containing content hashes. A CUDA device is recommended; CPU is supported but extraction was not benchmarked here. `--dry-run` lists the recipe without loading weights.

The original extractor is archived under`provenance/original/embedding/extract.py`. New feature serialization hashes may differ by PyTorch version; numerical equivalence must be checked against reference predictions. No automatically substituted model or random features are accepted.
