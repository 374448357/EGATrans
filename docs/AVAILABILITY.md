# Resources and remaining release items

[中文](AVAILABILITY_ZH.md)

| Resource | Included / how to obtain |
|---|---|
| Downstream inputs and splits | `interaction/data/`, `Affinity/data/`; frozen input CSVs retain labels and row identity. See `DATA_SCHEMA.md`. |
| AptaDB record-to-result table | `Affinity/results/aptadb_values_with_egatrans_predictions.csv`:593 processed records,514 test predictions,79 excluded;588 unique/2 ambiguous/3 unresolved raw mappings. `aptadb_table_audit.json` is the existing join audit. All raw candidates are kept. |
| AptaDB extraction source | `Affinity/data/aptadb/` snapshots/source URLs; `Affinity/build_review_table.py` joins the supplied records and predictions. Old web collection has not been revalidated; do not redownload over these snapshots. |
| Pretraining inputs | Not distributed: mutation table, saved Chai inputs/structures, Raw/Dif energy pairs, ipTM files, original benchmark exclusion tables. Required fields/tree: `pretrain_data/README.md`. Public access/permission pending. |
| Protein feature model | [Official ESM repository](https://github.com/facebookresearch/esm). Obtain `esm2_t36_3B_UR50D.pt` and its contact-regression companion. Expected identities: `embedding/config.json`; rebuild features with `scripts/features.sh`. No embedding tensors in Git. |
| Reference pretraining weight | Classification: albumin-subset seed15/pre50. Regression: full-data seed15/LR1e-5/pre10. Both model files are retained locally and excluded from this Git release; hashes in `results/metadata/release_weights.json`. |
| Full fitted fold models | Names/epochs/hashes in `configs/checkpoints.json`, saved transforms under `results/metadata/`; the ten model binaries are excluded from Git. Supply a local weight root with the mapped classification/ and regression/ filenames. |
| No-PT fitted fold models | `configs/checkpoints_no_pt.json`; archived run/job/epoch/hash evidence in `results/metadata/no_pt_source_records.json`. Place in a separate external root using the mapped names. Public URL/DOI pending. |
| Predictions and statistics | `interaction/results/`, `Affinity/results/`, `results/predictions/`, `analysis/tables/inputs/` and `reference/`. No retraining is required to inspect these saved files. |

The 12 selected checkpoint files remain local. This Git release contains their metadata and saved predictions, but no model binaries or model download URL. Historical inference audits describe verification performed with the local weights. A fresh training output can be used via `--run-dir`, but is not called the historical paper model.

**Items requiring author confirmation:** redistribution permission for source data/third-party assets; an explicit project license (not assigned here); the exact AptaDB measurements/extraction history for the5 unresolved/ambiguous mappings and suspected LOD-as-Kd legacy records; the manuscript categorical-GCE equation versus the implemented continuous generalized error; a complete raw-sequence → structure/energy generation recipe; per-sample FoldX comparison outputs; archived weights/DOI and a tested dependency lockfile. No labels, formulas, manuscript MD energies or old ablation versions were corrected during organization.

Third-party provenance: [ESM](https://github.com/facebookresearch/esm) for frozen protein features; [AptaTrans](https://github.com/PNUMLB/AptaTrans) and [CoPRA](https://github.com/hanrthu/CoPRA) as README/workflow-organization references only in this change. Their methods/hyperparameters are not substituted into EG-ATrans. Existing historical source/license headers remain; this work does not grant new rights over upstream code or database records.

Reviewed requests cover exact AptaDB values/predictions, missing inputs and glue code, module-level running instructions, evaluation uncertainty, and archival code access. The supplied join, shell entries, schemas, fixed statistical source and checkpoint maps address the materials already available. Download access, unresolved provenance and scientific validation gaps above remain open; repository organization alone does not establish reproducibility.

The MCTS search/model code, four initial tables and archived results are now included. External checkpoint/layer36 feature hashes are in `MCTS/config.json`; public download URLs remain pending. The portable CIF/FoldX entry is included, while full raw-sequence-to-Chai/energy reconstruction still requires external tools/inputs. Observed package constraints are supplied; independent clean installation remains unverified.
