# Data and model paths

[中文](AVAILABILITY_ZH.md) · [Running the workflow](../README.md)

- **Downstream data:** classification records and five-fold splits are in `interaction/data/`; regression records and splits are in `Affinity/data/`. AptaDB snapshots and record mappings are in `Affinity/data/aptadb/`.
- **Reference models:** use the layout in [checkpoints/README.md](../checkpoints/README.md). Fine-tuning takes a file under `checkpoints/pretraining/`; reference prediction takes `--checkpoint-dir checkpoints`.
- **Final results:** CSV/Excel predictions are in `results/predictions/`; reported metrics are in `results/revised_pretrained_metrics.csv`.
- **ESM features:** prepare the ESM2 t36/3B model and contact-regression companion from [ESM](https://github.com/facebookresearch/esm), then run `embedding/compute.py`. Keep the generated `features.json` with its `.pt` files.
- **Energy pretraining:** `pretrain_data/prepare.py` reads the original mutation table, Chai structures/confidences and FoldX Raw/Dif files. Required paths are described in [pretrain_data/README.md](../pretrain_data/README.md). The 305-parent data package is a subset and does not replace the complete input required by this training recipe.
- **MCTS:** initial candidates and historical result tables are in `MCTS/`. Its screening model and layer-36 features follow [MCTS/README.md](../MCTS/README.md).
- **MD:** parameters and numerical results are in `MD/`. Supply the minimized systems, topology, index and force field using the layout in [MD/README.md](../MD/README.md).
- **Figures:** `analysis/reproduce.py` uses included result tables. The four manuscript scripts in `plotting/` read the source files identified below `DATA_ROOT` in each script; those source files must be available at that location.

Original source and license headers remain; no additional rights over upstream code or database records are granted.
