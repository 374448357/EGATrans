# EG-ATrans

[中文](README_ZH.md) · [Resources and release gaps](docs/AVAILABILITY.md) · [Table schemas](docs/DATA_SCHEMA.md) · [Source provenance](docs/SOURCES.md)

Code and saved predictions for aptamer–protein interaction classification and affinity regression. The main workflow is **data preparation → features → pretraining → fine-tuning → prediction → metrics**. Existing splits, labels, model definitions and training algorithms are retained.

The revised reference weights are task-specific: **classification uses albumin-subset seed15/pre50; regression uses full-data seed15/LR1e-5/pre10**. These are different pretraining models. See [model/table audit](results/REVISED_MODEL_AUDIT.md). The No-PT map and analysis/tables retain the historical experiments and are not the revised matched controls.
For reference fine-tuning use `--pretrained checkpoints/pretraining/classification_pre50.pt` for classification, or `--pretrained checkpoints/pretraining/regression_pre10.pt` for regression. The full-data pretraining workflow below creates a new pre10 experiment; it does not reproduce albumin-subset pre50 pretraining. Inference with `--checkpoint-dir checkpoints` loads task-specific masking (classification off, regression on).


## Installation and resources

Use an isolated Python3.12 environment; see [environment and paths](docs/SETUP.md). In an existing environment:

```bash
python -m pip install -r requirements-model.txt -c constraints-tested.txt
# For saved-table statistics only:
python -m pip install -r requirements-analysis.txt
```

The environment file, observed-version constraints and import checker are supplied; this is not a complete lockfile or a clean-install validation claim. Training requires one allocated CUDA GPU with at least 20 GiB free. Shell scripts use `PYTHON` if set, otherwise `python`. They do not allocate GPUs, submit jobs, download resources, or run preceding stages automatically.

Included: downstream raw/split tables, saved predictions, configuration and checkpoint identity maps, and fixed-prediction Table 1/2 inputs. **Model checkpoint binaries are excluded from this Git release.** Identities and SHA256 hashes for the two selected pretraining models and ten fitted fold models are retained; obtain the weights separately before using commands that reference `checkpoints/`. Final Excel/CSV tables are together in `results/predictions/`; see [upload inventory](README_FOR_UPLOAD_ZH.md). Pretraining records, ESM weights and embeddings remain external. See [resources](docs/AVAILABILITY.md) before attempting training or inference.

## Main commands

Run from this repository; quoted variables below must be set to your own paths. Outputs must be new paths. Each entry supports `--help`.

**1. Data.** The exact downstream splits are already in `interaction/data/splits/` and `Affinity/data/splits/`; do not regenerate them. To join the included AptaDB snapshots, existing labels, folds and predictions (no new labels or inference):

```bash
bash scripts/prepare.sh aptadb --output "$OUT/aptadb"
```

An already generated join is in `Affinity/results/aptadb_values_with_egatrans_predictions.csv`. Five ambiguous/unresolved raw mappings remain flagged. To prepare the historical full-data pretraining tables from externally supplied source records and saved structure/energy files:

```bash
bash scripts/prepare.sh pretraining --source "$MUTATION_CSV" \
  --chai-root "$CHAI_ROOT" --benchmark-records "$BENCHMARK_RECORDS" \
  --output "$OUT/prepared"
```

See [pretraining input requirements](pretrain_data/README.md). This reuses the existing label/split procedure; it does not generate structures, mutations or energies.

**2. Features.** The ESM model and its contact-regression companion must be obtained separately. The existing recipe uses ESM2 t36/3B, layer33, 2560 channels, truncated to at most1022 residues. The network positional limit1700 is separate from the extractor limit. RNA is encoded inside the model input adapter, without an external embedding file.

```bash
# Published downstream protein list
bash scripts/features.sh --model "$ESM_MODEL" --output "$OUT/downstream_features" --device cuda
# Full pretraining protein list emitted by step 1
bash scripts/features.sh --model "$ESM_MODEL" --proteins "$OUT/prepared/proteins.csv" \
  --output "$OUT/pretraining_features" --device cuda
```

**3. Pretraining.** Fixed released recipe: seed15, peak LR1e-5, 300-epoch scheduler/30-epoch warmup, stop after20 epochs, save every epoch, full internal evaluation every10.

```bash
bash scripts/pretrain.sh --inputs "$OUT/prepared/inputs" \
  --features "$OUT/pretraining_features/features.json" --output "$OUT/pretrain"
```

This full-data recipe uses transfer stage `epoch_0010.pt`, with unmasked pretraining and masked downstream training. It is the regression reference recipe. The classification reference instead loads the archived albumin-subset pre50 weight and uses unmasked downstream inference.

**4. Downstream training.** `fold 0–4` means original F1–F5. Run each fold independently with the same source checkpoint. Classification uses Adam1e-4 and the recorded sampling/augmentation/BCE procedure; regression uses AdamW1e-4, effective batch32/microbatch4 and the existing Mixup loss. Both retain300 epochs, warmup/cosine and the frozen [configuration](configs/downstream.json).

```bash
# Classification reference: the selected albumin-subset pre50 weight
bash scripts/train.sh classification --fold 0 --features "$OUT/downstream_features/features.json" \
  --pretrained checkpoints/pretraining/classification_pre50.pt --output "$OUT/classification_f0"
# Regression: a new execution of the full-data pre10 recipe
bash scripts/train.sh regression --fold 0 --features "$OUT/downstream_features/features.json" \
  --pretraining-run "$OUT/pretrain" --output "$OUT/regression_f0"
```

To use the task-specific pinned historical weight, replace `--pretraining-run` with `--pretrained "$PRETRAINED"` (SHA256 checked). For No-PT, omit both options. Transfer strictly loads the shared backbone, discards the two energy heads and freshly initializes the task head. A new run is not labelled as a reproduced historical result.

**5. Prediction.** This entry re-infers the frozen test split with the complete fitted fold model; it never resets its head. Choose either a completed training directory or a reference weight directory:

```bash
bash scripts/predict.sh classification --fold 0 --run-dir "$OUT/classification_f0" \
  --features "$OUT/downstream_features/features.json" --output "$OUT/classification_f0.csv" --device cuda
bash scripts/predict.sh regression --fold 0 --checkpoint-dir "$FITTED_WEIGHTS" --profile pretrained \
  --features "$OUT/downstream_features/features.json" --output "$OUT/regression_f0.csv" --device cuda
```

Reference weight filenames/epochs/hashes: [Full](configs/checkpoints.json), [No-PT](configs/checkpoints_no_pt.json). Use `--profile scratch` with the No-PT weight root. Original columns are retained; classification adds probability and the fixed `>=0.5` label, regression restores the saved training-fold target scale. `fold` in exported predictions is zero-based. This CLI targets the published test splits, not an arbitrary-sequence screening service.

**6. Metrics and existing Table 1/2 statistics.** No weights are needed. These commands compute results only when explicitly invoked; no figures or MD analysis are launched.

```bash
bash scripts/evaluate.sh predictions --task classification \
  --predictions results/predictions/classification_predictions.csv --output "$OUT/classification_metrics"
bash scripts/evaluate.sh predictions --task regression \
  --predictions results/predictions/regression_predictions.csv --output "$OUT/regression_metrics"
# Archived Table 1/2 protocol, all85 fixed prediction inputs; potentially slow CPU work
bash scripts/evaluate.sh tables --output "$OUT/tables12"
```

The first mode also accepts multiple per-fold prediction CSVs; it emits mean±sample SD only for all five folds. The second reuses the existing5000-draw paired exact-protein-cluster bootstrap, equal-fold averaging and percentile95% CI. See [statistics](analysis/tables/README.md); already computed outputs are in `analysis/tables/reference/`. No CI algorithm or paper number was changed during packaging.

## MCTS candidate search

The recovered [MCTS module](MCTS/README.md) includes the search, historical scorer, encoding, layer36 feature entry, four target seed tables, archived result tables and source hashes. Its historical layer36 checkpoint is separate from the layer33 main workflow above.

```bash
bash scripts/mcts.sh --protein-id CD4 --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$MCTS_EMBEDDINGS/CD4.pt" --output "$OUT/mcts_cd4" --dry-run
```

Remove `--dry-run` to search; default device is CPU. Use `--device cuda` for an allocated GPU. New outputs record inputs and parameters; archived tables are neither overwritten nor claimed reproduced. This core completion does not add SELEX or ablation experiment runners.

For upstream CIF conversion / FoldX RNAScan use the [portable structure entry](pretrain_data/structure_tools/README.md); original historical scripts remain as provenance.

## Interpretation and validation boundary

The archived trainer selects the maximum **test AUC** / minimum **test RMSE** over all300 epochs, with strict improvement (earliest tie). Metrics in a row use that one checkpoint. Final-epoch and train-loss choices remain separate exports. This rule is verified in `runtime/core/train.py`; it retains test-selection and repeated-exploration bias. Fold SD is not95% CI, and fixed-model bootstrap intervals do not remove that bias or include retraining uncertainty.

The full-data regression pretraining loss is the recorded ipTM-weighted generalized **regression** error, not categorical probability GCE. AptaDB target meanings, the manuscript equation correspondence, unresolved raw mappings, and unarchived external resources are listed as release gaps. Validation of the added MCTS workflow is scoped in the [check notes](checks/README.md); no full search, retraining or end-to-end scientific rerun is claimed.


## Figure plotting code

[Fig.2 regression](plotting/fig2_regression.py), [Fig.3 ablation](plotting/fig3_ablation.py), [Fig.4 SELEX](plotting/fig4_selex.py), [Fig.5 MD](plotting/fig5_md.py). These are archived plotting scripts with historical figure numbers in their filenames; the revised manuscript numbering may differ. Their input paths refer to the original server experiment tree, and all manuscript-specific inputs are not bundled in this Git release. Configure the paths at the top of each file and supply the corresponding inputs before running. Outputs go to plotting/generated/fig2 through fig5. For plots and metric checks that use only the included final predictions and MD numerical summaries, run `python analysis/reproduce.py --output "$OUT/reproduced"`. Fig.1 is a manually composed schematic.
