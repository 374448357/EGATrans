# Required resources

[中文](AVAILABILITY_ZH.md)

| Resource | Location or requirement |
|---|---|
| Downstream records and five-fold splits | Included in `interaction/data/` and `Affinity/data/`. |
| AptaDB source snapshots and record mapping | `Affinity/data/aptadb/`; generated record/prediction join in `Affinity/results/`. Five ambiguous/unresolved raw mappings remain flagged. |
| Final predictions and reported metrics | `results/predictions/`, `results/revised_pretrained_metrics.csv`. |
| Protein features | Obtain the ESM2 t36/3B model and contact-regression companion from [ESM](https://github.com/facebookresearch/esm), then run `embedding/compute.py`. No embedding tensors are included. |
| Reference model weights | Not included. Required filenames, epochs and SHA256 are in `Affinity/configs/` and `interaction/configs/`, and `results/metadata/`. No public weight download URL is provided. |
| Pretraining data | External source mutation records, Chai structures/confidences and FoldX Raw/Dif files; fields in `pretrain_data/README.md`. The separately prepared 305-parent package is not included here. |
| MCTS inputs | Seed tables and historical result tables are included; historical layer36 checkpoint/features must be supplied separately as specified in `MCTS/config.json`. |
| MD | Parameters and saved numerical outputs are included. Full systems, force fields, trajectories and external simulation tools must be supplied separately. |
| Historical comparison tables | `analysis/tables/inputs/` and its statistical code; these are not the complete revised paper comparisons. |
| Manuscript plots | Scripts are included, but their manuscript-specific external inputs remain necessary. |

Saved-prediction analysis runs without weights. Inference, training, sequence search and full simulations require the resources above. Original source/license headers remain; no new rights are granted over upstream code or database records.
