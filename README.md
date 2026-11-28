# EG-ATrans

[中文说明](README_ZH.md) · [Data columns](docs/DATA_SCHEMA.md) · [External resources](docs/AVAILABILITY.md)

EG-ATrans predicts protein–aptamer interactions and binding affinity. The workflow uses structural-energy supervision for pretraining, followed by classification or regression fine-tuning. This repository also includes MCTS candidate search, molecular dynamics (MD) execution and figure scripts.

**Workflow: installation → data preparation and FoldX → protein features → pretraining → fine-tuning → prediction → evaluation → MCTS → MD → plotting.**

| Chapter | Purpose |
|---|---|
| [1. Installation](#installation) | Set up the environment and external resources |
| [2. Data preparation and FoldX](#data) | Use the supplied splits or prepare structural-energy labels |
| [3. Protein features](#features) | Extract ESM2 residue embeddings |
| [4. Energy pretraining](#pretraining) | Configure and train the two-head energy model |
| [5. Downstream fine-tuning](#finetuning) | Train on the supplied classification/regression data or your own labeled data |
| [6. Prediction](#prediction) | Load newly trained or reference fold models |
| [7. Evaluation](#evaluation) | Calculate fold metrics and inspect the supplied results |
| [8. MCTS](#mcts) | Search for candidate aptamer sequences |
| [9. MD](#md) | Run simulations from prepared molecular systems |
| [10. Plotting](#plotting) | Plot numerical results and manuscript figures |

With pretrained weights, start at Chapters 3 and 5. With fitted downstream weights, start at Chapters 3 and 6. To analyze the supplied predictions without weights or a GPU, use Chapters 7 and 10.

Run commands in **Linux Bash**, including a VS Code Remote-SSH terminal, from the repository root unless stated otherwise. Use fresh output paths when repeating commands. Classification and regression use different reference pretraining runs; MCTS uses a separate historical screening model.

<a id="installation"></a>

## 1. Installation

### Environment

```bash
git clone https://github.com/374448357/EGATrans.git
cd EGATrans
conda create -n egatrans python=3.12 -y
conda activate egatrans
python -m pip install -r requirements-model.txt -c constraints-tested.txt
```

| Component | Checked version or requirement |
|---|---|
| Operating system | Linux x86_64; checked on CentOS Linux 8 |
| Python / PyTorch | 3.12.12 / 2.7.1 |
| NumPy / pandas / scikit-learn | 1.26.4 / 2.3.1 / 1.6.1 |
| fair-esm / ViennaRNA | 2.0.0 / 2.7.1 |
| Model training | Exactly one allocated CUDA GPU visible to the process, with at least 20 GiB free VRAM |
| Prediction | CPU or CUDA, selected with `--device` |
| FoldX / GROMACS | Install separately; the MD entry requires GROMACS 2025.1 |

Other package versions are listed in [constraints-tested.txt](constraints-tested.txt). For analysis and numerical plotting only, replace the final installation command with:

```bash
python -m pip install -r requirements-analysis.txt -c constraints-tested.txt
```

### External files

The repository contains downstream data and splits, final prediction CSV/Excel files, MD numerical results and code. Research checkpoints, ESM weights/features, complete pretraining inputs and complete MD systems are separate resources. Public download URLs for the research checkpoints and these large research inputs have not yet been provided.

Examples below use `/data/egatrans_resources/`; replace it with your actual resource location:

```text
/data/egatrans_resources/
├── esm/
│   ├── esm2_t36_3B_UR50D.pt
│   └── esm2_t36_3B_UR50D-contact-regression.pt
├── checkpoints/
│   ├── pretraining/
│   │   ├── classification_pre50.pt
│   │   └── regression_pre10.pt
│   ├── classification/       # fold0_best_auc.pth through fold4_best_auc.pth
│   └── regression/           # fold0_best_rmse.pth through fold4_best_rmse.pth
├── pretraining/
│   ├── muta_data_1700.csv
│   ├── benchmark_records/
│   └── chai/                # chai1_in/ and outputs/
├── mcts/                    # screening checkpoint and layer-36 features
└── md/                      # systems/ and forcefield/
```

Obtain the ESM2 model and companion file from the [official ESM repository](https://github.com/Biohub/esm-archive). Their hashes are checked against `embedding/config.json`. Research weight identities are recorded in the task-local `configs/checkpoints.json` and `results/metadata/pretraining_profiles.json`.

<a id="data"></a>

## 2. Data preparation and FoldX

### 2.1 Use the supplied downstream data

Classification uses `interaction/data/splits/`; regression uses `Affinity/data/splits/`. Both provide protein sequences (`Protein_seq`), aptamer sequences (`Sequence`), embedding keys (`embedding_key`) and targets (`y`). Classification targets are binary; the reference regression target is `Affinity_logP`. Preserve the supplied splits when reproducing the reference workflow.

| Paper fold | CLI fold | Classification train / test | Regression train / test |
|---|---|---|---|
| F1 | `--fold 0` | 2,314 / 580 | 411 / 103 |
| F2 | `--fold 1` | 2,309 / 580 | 411 / 103 |
| F3 | `--fold 2` | 2,306 / 580 | 410 / 103 |
| F4 | `--fold 3` | 2,313 / 580 | 411 / 103 |
| F5 | `--fold 4` | 2,311 / 580 | 411 / 102 |

The five test folds contain 2,900 classification and 514 regression records. Training counts above are the actual saved counts. The regression workbook also records 79 excluded entries. Column meanings are described in [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md). Instructions for your own labeled data are in Section 5.5.

### 2.2 Run FoldX on an existing structure

**Input:** an existing protein–RNA complex in CIF format, a FoldX executable and its auxiliary resource directory.

Convert the structure to PDB:

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input /data/complex.cif \
  --output generated/structure/complex.pdb
```

Run the RNA mutation scan:

```bash
python pretrain_data/structure_tools/run.py rna-scan \
  --input generated/structure/complex.pdb \
  --foldx /opt/foldx/foldx \
  --foldx-workdir /opt/foldx \
  --output generated/foldx_scan \
  --output-prefix 0
```

The second command invokes FoldX `RNAScan` with `--complexWithRNA=true`. `--foldx-workdir` identifies the auxiliary resources; `--output-prefix` sets the output prefix. Raw files provide matched WT/mutant energies, Dif files check their differences, and `foldx.log` records execution.

These commands process one existing structure. The repository does not currently provide a portable command that starts from raw sequences, runs all Chai predictions and generates the complete pretraining collection.

### 2.3 Prepare energy labels

**Input:** the original mutation table and matching structural calculations:

| Input | Required content |
|---|---|
| `muta_data_1700.csv` | 448,928 records; `TargetID`, `Apta_index`, `Protein_seq`, `inplaced_Sequence`, `inplaced_energy` |
| `benchmark_records/` | Original `classification_records.csv` and `regression_records.csv`, containing `Protein_seq` and `Sequence` |
| `chai/chai1_in/` | FASTA files named by `{Apta_index}_{TargetID}`, containing protein and RNA sequences |
| `chai/outputs/` | Matching structures, Raw/Dif `.fxout` files and `.npz` scores containing `iptm`; exact layout in `pretrain_data/README.md` |

```bash
python pretrain_data/prepare.py \
  --source /data/egatrans_resources/pretraining/muta_data_1700.csv \
  --chai-root /data/egatrans_resources/pretraining/chai \
  --benchmark-records /data/egatrans_resources/pretraining/benchmark_records \
  --output generated/pretraining_data
```

The preparation procedure matches WT/mutant records, defines `E = E_mutant` and `delta = E_mutant − E_WT`, excludes exact downstream protein–aptamer pairs, averages repeated same-parent sequences, and min–max normalizes each target within each parent. Confidence weights are 0.4 for `ipTM > 0.4`, 0.25 for `0.25 < ipTM ≤ 0.4`, and 0.1 otherwise. Connected parent groups are split with seed 3, assigning 20% of groups to validation.

| Output under `generated/pretraining_data/` | Contents and next use |
|---|---|
| `inputs/pretraining_train.csv` | 270,681 training rows for pretraining |
| `inputs/pretraining_validation.csv` | 67,100 internal validation rows |
| `inputs/normalization.csv` | Parent-specific target transformations |
| `proteins.csv` | 152 unique proteins for feature extraction |

Prepared training fields include `Sequence`, `embedding_key`, `y_E`, `y_delta` and `weight`. The full recipe uses 1,400 parent pairs and 337,781 normalized records after excluding 13,770 raw exact-pair observations and aggregating duplicates. The planned **305-parent computational-data package is not yet included in Git and cannot replace the complete inputs required here**. These targets are relative structural-energy proxies, not measured affinity; exact-pair exclusion does not imply protein-disjoint evaluation.

<a id="features"></a>

## 3. Protein features

**Input:** a protein table containing `embedding_key` and `Protein_seq`, plus the ESM2 t36/3B model. Each embedding key is the SHA256 of the complete uppercase protein sequence.

The main workflow uses **layer 33**, 2,560-dimensional residue embeddings, with ESM frozen in float32 evaluation mode. BOS/EOS tokens are removed; sequences longer than 1,022 residues are truncated to their first 1,022 residues. Aptamers are encoded during training/prediction using six-channel one-hot representations that preserve T/U differences.

Extract features for the prepared pretraining data:

```bash
python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --proteins generated/pretraining_data/proteins.csv \
  --output generated/pretraining_features \
  --device cuda
```

Extract features for the supplied downstream data:

```bash
python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --proteins embedding/proteins.csv \
  --output generated/downstream_features \
  --device cuda
```

The supplied downstream list has 283 unique proteins. **Output:** `.pt` tensors and a `features.json` index in each output directory. Pass this index to subsequent `--features` arguments and keep it together with its tensors. If using an existing pretrained checkpoint, only downstream features are needed.

<a id="pretraining"></a>

## 4. Energy pretraining

### 4.1 Model architecture

The aptamer and protein branches project and encode their inputs separately. Cross-attention uses aptamer queries and protein keys/values. Residual connections, LayerNorm and a feed-forward block precede aptamer-position pooling and the task head.

| Parameter | Effective setting |
|---|---|
| Aptamer / protein input dimensions | 6 / 2,560 |
| Hidden dimension | 256 |
| Attention heads | 8, with 32 dimensions per head |
| Transformer encoder layers | 3 per branch |
| Encoder feed-forward width / activation | 256 / ReLU |
| Encoder dropout | 0.1 |
| Positional embeddings | One learned `1700 × 256` table used by both branches |
| Cross-attention | One module, 8 heads, dropout 0 |
| Fusion feed-forward block | `256 → 256 → 256`, GELU |
| Downstream head | `Linear(256,1)` |
| Pretraining heads | Two `Linear(256,1)` heads for delta and E |
| Downstream parameter count | 3,863,297, excluding frozen ESM |
| Linear / positional initialization | Xavier normal with zero bias / normal with SD 0.02 |

These are the settings passed by `backbone()`, not unused constructor defaults. Both reference energy-pretraining runs retain historical unmasked attention/pooling. Classification fine-tuning also uses no padding masks; regression fine-tuning uses masks and valid-position pooling.

### 4.2 Pretraining hyperparameters

| Parameter | Classification reference pretraining | Regression reference pretraining |
|---|---|---|
| Data | Historical albumin subset: 1,057 train / 295 validation | Full recipe: 270,681 train / 67,100 validation |
| Seed | 15 | 15 |
| Optimizer | AdamW | AdamW |
| Scheduled peak learning rate | `1e-4` | `1e-5` |
| Weight decay | `1e-5` | `1e-5` |
| Effective batch / microbatch | 32 / 4 | 32 / 4 |
| Gradient clipping norm | 1.0 | 1.0 |
| Scheduler budget | 300 epochs | 300 epochs |
| Warmup | 10% of optimizer steps, approximately 30 epochs | Same |
| Minimum learning rate | `1e-6` | `1e-6` |
| Executed epochs | 300 | 20 |
| Validation interval | 10 epochs | 10 epochs |
| Objective | ipTM-weighted MSE, averaged over two heads | ipTM-weighted generalized regression error, `q=0.7` |
| Transferred checkpoint | Epoch 50, minimum internal validation mean-head MSE | Fixed epoch 10 |
| Resource filename | `classification_pre50.pt` | `regression_pre10.pt` |

The optimizers use PyTorch defaults `betas=(0.9,0.999)` and `eps=1e-8`. Learning rate changes at each optimizer update, with linear warmup followed by cosine decay and a `1e-6` floor. The full-data run stops at epoch 20 while still within its 300-epoch schedule's warmup; the configured peak is not a constant learning rate.

The current public `pretrain_data/run.py` implements the **right-hand full-data recipe**. It does not recreate the historical albumin-subset MSE/pre50 run. Classification pretraining values above were checked against that run's saved configuration and report; model identities are in `results/metadata/pretraining_profiles.json`.

### 4.3 Run full-data pretraining

**Input:** the training/validation tables from Chapter 2 and pretraining features from Chapter 3.

```bash
python pretrain_data/run.py \
  --inputs generated/pretraining_data/inputs \
  --features generated/pretraining_features/features.json \
  --output generated/pretraining_run
```

Active settings are in `pretrain_data/config.json`, under `pretraining` and `execution`. `stop_after_epoch=20` controls execution; `epochs=300` controls the schedule. For each sample and head, the objective transforms squared error first, then applies its confidence weight and averages over samples and heads:

```text
e_ih = (prediction_ih − target_ih)²
g(e) = ((1 + e)^0.7 − 1) / 0.7
L = mean_over_samples_and_heads(weight_i × g(e_ih))
```

**Output:** `epoch_0001.pt` through `epoch_0020.pt`, evaluation records every ten epochs, configuration, history and completion records. To transfer the new epoch-10 model into regression, pass the complete output directory through `--pretraining-run`, as shown in Section 5.3.

<a id="finetuning"></a>

## 5. Downstream fine-tuning

### 5.1 Training hyperparameters

Transfer copies the shared sequence network, discards both energy-specific heads and initializes a new task head. The shared network and task head are fine-tuned; ESM features remain frozen.

| Parameter | Classification | Regression |
|---|---|---|
| Reference pretraining | Albumin-subset pre50 | Full-data pre10 |
| Seed / epochs | 42 / 300 | 42 / 300 |
| Optimizer | Adam | AdamW |
| Scheduled peak learning rate | `1e-4` | `1e-4` |
| Weight decay | `1e-8` | `1e-8` |
| Effective batch | 32 | 32 |
| Microbatch | Full batch 32 | 4 with gradient accumulation |
| Evaluation batch | 32 | 4 |
| Warmup / schedule | 10% of steps / cosine | Same |
| Minimum learning rate | `1e-6` | `1e-6` |
| Gradient clipping | Not enabled in the classification loop | Norm 1.0 |
| Padding masks | Disabled | Enabled |
| Target transformation | Binary labels | Training-fold mean and population SD |
| Sampling / augmentation | Inverse-class-frequency sampling with replacement; weak/strong/negative augmentation | Within-microbatch mixup, `alpha=1.0` |
| Objective | Three BCE terms, consistency and negative-margin terms | Generalized regression loss, `q=0.7`, `eps=1e-8` |
| Evaluation frequency | Every epoch | Every epoch |
| Classification threshold | 0.5 | Not applicable |
| Historical checkpoint selection | Maximum test AUC over 300 epochs | Minimum test RMSE over 300 epochs |

Adam/AdamW use `betas=(0.9,0.999)` and `eps=1e-8`. Settings are in the task-local `configs/downstream.json`, `configs/pretraining_profile.json`, training and loss modules. The source profile overrides generic padding-mask settings.

For classification, weak augmentation chooses reversal or appending three identical U/A bases. Strong/negative augmentation selects positions using normalized positional entropy or its inverse, respectively, and mutates at most three positions using A/U/C/G/T. The active mode is probabilistic, so the constructor's 0.75 entropy threshold is inactive. The five optimized terms have unit weights; the loss-balancer parameters are fixed at zero. The negative-margin value is 0.3. A temperature-0.07 contrastive term is calculated but **not included in backpropagation**; classification mixup is disabled in this reference run.

Regression samples `lambda ~ Beta(1,1)` and mixes features within each microbatch. It first averages the mixed squared error, then applies the generalized transformation:

```text
e = lambda × mean((prediction − y_a)²) + (1 − lambda) × mean((prediction − y_b)²)
L_regression = ((1 + e + 1e-8)^0.7 − 1) / 0.7
```

This reduction order differs from the per-sample transform used during energy pretraining.

### 5.2 Train using the supplied data

**Input:** the supplied fold CSVs, downstream features from Chapter 3 and the appropriate pretrained checkpoint. This loop runs classification and regression for all five folds sequentially:

```bash
for fold in 0 1 2 3 4; do
  python interaction/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained /data/egatrans_resources/checkpoints/pretraining/classification_pre50.pt \
    --output "generated/training/classification_fold${fold}"

  python Affinity/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained /data/egatrans_resources/checkpoints/pretraining/regression_pre10.pt \
    --output "generated/training/regression_fold${fold}"
done
```

For one fold, use the corresponding command with `--fold 0` through `4`. `--pretrained` expects an energy-pretrained model, not a fitted downstream fold model.

### 5.3 Fine-tune from a new pretraining run

If Chapter 4 was executed, this alternative transfers its complete epoch-10 model into regression:

```bash
for fold in 0 1 2 3 4; do
  python Affinity/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretraining-run generated/pretraining_run \
    --output "generated/training/regression_new_pretrain_fold${fold}"
done
```

Use either `--pretrained` or `--pretraining-run`. Omitting both trains a randomly initialized task network using the same frozen ESM features. New training results are not automatically identical to the historical reference.

### 5.4 Training outputs and selection

| Output in each training directory | Purpose |
|---|---|
| `test_selected_all_epoch_best.pt` | Checkpoint selected over all 300 epochs |
| `test_selected_all_epoch_predictions.csv` | Its test predictions |
| `last.pt` | Final training state |
| `target_transform.json` | Regression training-fold mean and SD |
| `config.json`, `history.jsonl`, `report.json` | Effective configuration, epoch metrics and selection records |
| `DONE` | Training-completion marker |

Reference selected epochs, F1–F5: classification **242, 191, 180, 158, 172**; regression **109, 110, 23, 26, 16**. Patience-30 observers record events but do not stop training early.

The historical procedure uses test metrics for checkpoint selection; the regression pre10 choice also followed inspection of F3. These are exploratory results, not an unbiased evaluation with independent validation-based selection. Confidence intervals for fixed checkpoints do not remove that selection bias.

### 5.5 Train using your own labeled data

The training entries read split files from their task directories. The following example prepares **one regression train/test split** in a separate repository copy.

**Prepare two CSVs:** `/data/my_dataset/train.csv` and `/data/my_dataset/test.csv`, each with these columns:

| Column | Meaning |
|---|---|
| `original_row_index` | Unique integer source-record ID; no overlap between train and test |
| `Protein_seq` | Nonempty protein sequence in single-letter notation |
| `Sequence` | Nonempty aptamer sequence, preserving T/U differences |
| `y` | Numeric target, with its units/transformation defined by you |

Regression predictions return to your target scale, not automatically to the paper's `Affinity_logP` scale. Both splits need at least two records and nonconstant targets. For classification, both train and test must contain labels 0 and 1.

**Create a separate copy.** Execute the rest of this subsection inside `EGATrans-custom/`:

```bash
git clone https://github.com/374448357/EGATrans.git EGATrans-custom
cd EGATrans-custom
```

The following preparation reads your CSVs, creates embedding keys, replaces fold-1 input files in this copy and updates their checksums. It does not train or modify the model implementation.

```bash
python - <<'PY'
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

task_dir, prefix = Path("Affinity"), "regression"
source = Path("/data/my_dataset")
frames = {}
for split in ("train", "test"):
    df = pd.read_csv(source / f"{split}.csv")
    required = ["original_row_index", "Protein_seq", "Sequence", "y"]
    assert set(required) <= set(df.columns)
    assert len(df) >= 2 and df[required].notna().all().all()
    assert df.original_row_index.is_unique
    assert pd.to_numeric(df.original_row_index).mod(1).eq(0).all()
    for col in ("Protein_seq", "Sequence"):
        df[col] = df[col].astype(str).str.strip().str.upper()
        assert df[col].str.fullmatch(r"[A-Z]+").all()
    assert df.Sequence.str.len().le(1697).all()
    df["y"] = pd.to_numeric(df.y)
    assert np.isfinite(df.y).all() and df.y.nunique() > 1
    if prefix == "classification":
        assert set(df.y.unique()) == {0, 1}
    df["embedding_key"] = df.Protein_seq.map(
        lambda seq: hashlib.sha256(seq.encode()).hexdigest())
    frames[split] = df
assert set(frames["train"].original_row_index).isdisjoint(frames["test"].original_row_index)
assert set(zip(frames["train"].Protein_seq, frames["train"].Sequence)).isdisjoint(
    zip(frames["test"].Protein_seq, frames["test"].Sequence))
manifest_path = task_dir / "data_manifest.json"
manifest = json.loads(manifest_path.read_text())
for split, df in frames.items():
    rel = f"data/splits/{prefix}_{split}_1.csv"
    df.to_csv(task_dir / rel, index=False)
    manifest[rel] = hashlib.sha256((task_dir / rel).read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
proteins = pd.concat(list(frames.values()))[["embedding_key", "Protein_seq"]].drop_duplicates()
proteins["length"] = proteins.Protein_seq.str.len()
proteins.to_csv("custom_proteins.csv", index=False)
PY
```

The 1,697-base limit reserves three positions for classification's append augmentation. Only fold 1 is prepared here: **do not run the fivefold loop in this copy**, because its other folds still contain the supplied benchmark data. For your own fivefold study, replace all ten split CSVs, update each corresponding checksum and generate a protein list covering all inputs. Test record IDs must be unique across folds.

**Extract your features:**

```bash
python embedding/compute.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --proteins custom_proteins.csv \
  --output generated/custom_features \
  --device cuda
```

**Train on your data:**

```bash
python Affinity/run.py \
  --fold 0 \
  --features generated/custom_features/features.json \
  --pretrained /data/egatrans_resources/checkpoints/pretraining/regression_pre10.pt \
  --output generated/custom_regression_f0
```

For your own **classification** data, use a new copy, change `task_dir, prefix` in preparation to `Path("interaction"), "classification"`, prepare your classification CSVs and extract their features as above. Then run:

```bash
python interaction/run.py \
  --fold 0 \
  --features generated/custom_features/features.json \
  --pretrained /data/egatrans_resources/checkpoints/pretraining/classification_pre50.pt \
  --output generated/custom_classification_f0
```

Omit `--pretrained` for random task-network initialization. To change hyperparameters, edit the relevant configuration in your copy and update its SHA256 entry in the task's `data_manifest.json`; the training CLI has no `--lr` or `--epochs` flags. This data substitution retains the historical test-selection procedure. Independent validation-based selection requires an additional implementation; it is not supplied automatically.

After training, load your fitted model with `--run-dir`. For regression:

```bash
python Affinity/predict.py \
  --fold 0 \
  --run-dir generated/custom_regression_f0 \
  --features generated/custom_features/features.json \
  --output generated/custom_regression_predictions.csv \
  --device cpu
```

For classification, use `interaction/predict.py` with `generated/custom_classification_f0`. Prediction uses this copy's fold-1 test data. Return to the original `EGATrans/` directory before continuing with paper-reference examples.

<a id="prediction"></a>

## 6. Prediction

### 6.1 Use a newly trained model

**Input:** a completed training directory from Chapter 5 and the same protein feature index. For the first fold of each task:

```bash
python interaction/predict.py \
  --fold 0 \
  --run-dir generated/training/classification_fold0 \
  --features generated/downstream_features/features.json \
  --output generated/predictions/classification_fold0.csv \
  --device cpu
```

```bash
python Affinity/predict.py \
  --fold 0 \
  --run-dir generated/training/regression_fold0 \
  --features generated/downstream_features/features.json \
  --output generated/predictions/regression_fold0.csv \
  --device cpu
```

For other folds, change the fold number in the argument and both paths. If using Section 5.3, use `regression_new_pretrain_fold0` as the regression run directory. Set `--device cuda` for GPU prediction.

### 6.2 Use reference fitted checkpoints

Skip training if you already have the reference downstream weights. For classification fold 1:

```bash
python interaction/predict.py \
  --fold 0 \
  --checkpoint-dir /data/egatrans_resources/checkpoints \
  --features generated/downstream_features/features.json \
  --output generated/reference_predictions/classification_fold0.csv \
  --device cpu
```

For regression fold 1:

```bash
python Affinity/predict.py \
  --fold 0 \
  --checkpoint-dir /data/egatrans_resources/checkpoints \
  --features generated/downstream_features/features.json \
  --output generated/reference_predictions/regression_fold0.csv \
  --device cpu
```

The default profile is `pretrained`. The task's `configs/checkpoints.json` specifies each checkpoint and its SHA256.

### 6.3 Prediction outputs

| Column | Meaning |
|---|---|
| `prediction_score` | Classification probability after sigmoid |
| `prediction_label` | Classification decision at threshold 0.5 |
| `prediction_value` | Regression prediction after training-fold inverse transformation |

Reference regression predictions are on the `Affinity_logP` scale, not directly in nM or FoldX energy units. The entries read the task's test CSVs. Use Section 5.5 and `--run-dir` for your own labeled split; there is no general `--input` argument for arbitrary new pair CSVs.

<a id="evaluation"></a>

## 7. Evaluation

### 7.1 Evaluate new predictions

**Input:** prediction CSVs from Chapter 6. After predicting all five folds:

```bash
python analysis/metrics.py \
  --task classification \
  --predictions generated/predictions/classification_fold*.csv \
  --output generated/metrics/classification
```

```bash
python analysis/metrics.py \
  --task regression \
  --predictions generated/predictions/regression_fold*.csv \
  --output generated/metrics/regression
```

**Output:** `per_fold_metrics.csv`; when all five folds are present, also `fivefold_mean_SD.csv`. Means are equal-weight averages of fold metrics, and SD is the sample SD across folds. Do not mix predictions from different models or duplicate a test fold. A single-fold input produces only the corresponding fold metrics.

### 7.2 Evaluate the supplied predictions

These commands require neither checkpoints nor a GPU:

```bash
python analysis/metrics.py \
  --task classification \
  --predictions results/predictions/classification_predictions.csv \
  --output generated/saved_classification_metrics
```

```bash
python analysis/metrics.py \
  --task regression \
  --predictions results/predictions/regression_predictions.csv \
  --output generated/saved_regression_metrics
```

Final CSV/Excel files are in `results/predictions/`. Reported pretrained-model results are:

| Classification | Mean [95% CI] | Regression | Mean [95% CI] |
|---|---|---|---|
| AUC | 0.905 [0.879, 0.927] | RMSE | 0.903 [0.749, 1.052] |
| ACC | 0.871 [0.853, 0.888] | MAE | 0.597 [0.518, 0.687] |
| F1 | 0.757 [0.717, 0.792] | Pearson | 0.696 [0.583, 0.785] |
| MCC | 0.673 [0.622, 0.719] | C-index | 0.758 [0.713, 0.797] |

The commands recalculate fold metrics, means and SD; **they do not regenerate these 95% confidence intervals**. Reported intervals are stored in `results/revised_pretrained_metrics.csv`. `analysis/tables/run.py` retains historical comparison inputs and is not a reproduction entry for the entire current revised table.

To rebuild the association between original AptaDB records and predictions, run `python Affinity/build_review_table.py --output generated/aptadb_review`. This includes excluded records and preserves source associations.

<a id="mcts"></a>

## 8. MCTS candidate search

**Input:** the separate historical screening state dictionary, target-protein ESM2 **layer-36** embeddings and initial aptamer sequences. Do not substitute the main workflow's layer-33 index or a downstream training-state checkpoint.

### Existing targets

Initial candidate CSVs are supplied for CD4, HIV-RT, Thrombin and MS2CoatProtein. With the matching external resources, run:

```bash
python MCTS/run.py \
  --protein-id CD4 \
  --checkpoint /data/egatrans_resources/mcts/best_model.pt \
  --protein-embedding /data/egatrans_resources/mcts/CD4.pt \
  --iterations 5000 \
  --num-expand 10 \
  --c-puct 0.5 \
  --seed 9 \
  --output generated/mcts_cd4 \
  --device cuda
```

| Parameter | Default | Purpose |
|---|---|---|
| `--seed` | 9 | Random seed |
| `--iterations` | 5,000 | Search iterations |
| `--num-expand` | 10 | Candidate expansion count |
| `--c-puct` | 0.5 | Exploration coefficient |
| `--eval-batch-size` | 32 | Scoring batch |
| `--min-len` / `--max-len` | 30 / 80 | Generated-sequence length limits |
| Substitution / insertion / deletion | 0.50 / 0.35 / 0.15 | Mutation probabilities in the implementation |
| `--random-initialization` | Off | Start from one random 45-base sequence when enabled |
| `--save-threshold` | 0.95 | Score must be strictly above this threshold |
| `--save-min-high-count` | 10 | Minimum qualifying count for a separate output table |

Inputs are uppercased, U is converted to T and non-ATCG characters are removed. Initial sequences shorter than 30 bases are filtered; longer-than-80 initial sequences are not automatically truncated. Defaults are recorded in `MCTS/config.json`; historical candidate tables did not record complete run parameters, so these defaults do not establish exact reproduction of those tables.

**Output:** `all_candidates.csv`, `top100.csv`, and, when the qualifying condition is met, `qualified_top100.csv`. Scores are model outputs, not measured Kd.

### A new target

Prepare a FASTA with identifier `MY_TARGET` and a CSV with an `Aptamer_Sequence` column:

```bash
python MCTS/compute_embeddings.py \
  --model /data/egatrans_resources/esm/esm2_t36_3B_UR50D.pt \
  --fasta /data/egatrans_resources/mcts/new_target.fasta \
  --output generated/mcts_features \
  --device cuda
```

```bash
python MCTS/run.py \
  --protein-id MY_TARGET \
  --checkpoint /data/egatrans_resources/mcts/best_model.pt \
  --protein-embedding generated/mcts_features/MY_TARGET.pt \
  --initial-sequences /data/egatrans_resources/mcts/initial_candidates.csv \
  --output generated/mcts_newtarget \
  --allow-unverified-assets \
  --device cuda
```

The protein ID must match the FASTA identifier. `--allow-unverified-assets` records this as a new experiment because its inputs differ from the registered historical resources.

<a id="md"></a>

## 9. Molecular dynamics

### Input systems

`SELEX/data/` and `SELEX/structures/` provide five candidate RNAs and predicted structures, with identities recorded in `structure_mapping.json`. This is not a complete wet-lab SELEX read-processing pipeline.

For MD, supply GROMACS 2025.1 and the prepared resources:

```text
/data/egatrans_resources/md/
├── systems/apt1/ ... apt5/
│   ├── em.gro
│   ├── mole.top
│   ├── index.ndx
│   └── *.itp
└── forcefield/amber99sb-ildn.ff/
```

The entry starts from these minimized systems. It does not automatically predict structures, solvate them or build the complete systems.

### Simulation parameters

| Parameter | NVT equilibration | NPT equilibration | NVT production |
|---|---|---|---|
| Duration | 500 ps | 2 ns | 100 ns |
| Time step | 1 fs | 1 fs | 2 fs |
| Steps | 500,000 | 2,000,000 | 50,000,000 |
| Temperature | 310 K | 310 K | 310 K |
| Thermostat | V-rescale | V-rescale | Nose–Hoover |
| Temperature coupling time | 0.2 ps | 0.2 ps | 1.0 ps |
| Pressure coupling | None | C-rescale, 1 bar, 0.5 ps | None |
| Electrostatics / cutoff | PME / 1.0 nm | PME / 1.0 nm | PME / 1.0 nm |
| van der Waals cutoff | 1.0 nm | 1.0 nm | 1.0 nm |
| Constraints | LINCS, h-bonds | LINCS, h-bonds | LINCS, h-bonds |

Each candidate has three replicates with recorded initial-velocity seeds and the same minimized starting structure. Production is **NVT**. Production trajectories are saved every **100 ps** and logs/energies every 10 ps. Exact parameter files are in `MD/parameters/apt1/rep01/` and the corresponding directories for other systems/replicates.

### Run a simulation

First inspect the command plan for candidate 1, replicate 1:

```bash
python MD/run.py \
  --apt 1 --rep 1 \
  --resources /data/egatrans_resources/md \
  --output generated/md_apt1_rep01
```

To execute it:

```bash
python MD/run.py \
  --apt 1 --rep 1 \
  --resources /data/egatrans_resources/md \
  --output generated/md_apt1_rep01 \
  --execute
```

Change `--apt` from 1–5 and `--rep` from 1–3 for other runs. The entry verifies resources and executes equilibration followed by production.

<a id="plotting"></a>

## 10. Plotting

### 10.1 Plot supplied predictions and MD numerical results

**Input:** the prediction CSVs and MD numerical tables already in the repository.

```bash
python analysis/reproduce.py --output generated/summary_figures
```

**Output:** classification ROC, regression scatter plots, MD energy/RMSD summaries and verification records. This command does not run training or MD.

The supplied MD tables contain 30,030 RMSD rows and 3,030 per-frame energy records. RNA RMSD uses protein-backbone fitting and all RNA atoms including hydrogens. Energy summaries use 79.9–100 ns, 202 frames per replicate:

```text
TOTAL_STP = VDWAALS + EEL + EPB + ENPOLAR + EDISPER
```

There is no entropy correction; error bars are sample SD across three replicate means. Replotting numerical tables does not recompute trajectory fitting or PB physics, which require external trajectories and resources.

### 10.2 Manuscript figures

Each figure script contains its own data-reading logic. Set its top-level `DATA_ROOT` to the original figure-input collection before running it.

| Figure | Script | Inputs relative to `DATA_ROOT` |
|---|---|---|
| Fig. 2: regression | `plotting/fig2_regression.py` | `regression_train_test_plot_20261015/plot_data.csv`; `regression_models_a4_20261015/aptatrans_pretrained_predictions.csv` |
| Fig. 3: ablation | `plotting/fig3_ablation.py` | `ablation_results_20261119/snapshot.json` |
| Fig. 4: SELEX | `plotting/fig4_selex.py` | Sequence, summary and distance tables under `fig3_table3_20260919/revision_v2_fig3/source_data/` |
| Fig. 5: MD | `plotting/fig5_md.py` | Numerical, structural and rendering inputs under `fig4_text_refined_20261120/` and `fig4_interface_focus_20261124/` |

```bash
python plotting/fig2_regression.py
python plotting/fig3_ablation.py
python plotting/fig4_selex.py
python plotting/fig5_md.py
```

**Output:** PNG/PDF/SVG files under `plotting/generated/fig2/` through `fig5/`. These scripts require external input snapshots; the snapshots have not been automatically replaced with every latest revised result. Check the data version when regenerating manuscript figures. No automatic Fig. 1 architecture-drawing script is supplied.

## Configuration and availability

| Settings | Location |
|---|---|
| ESM model and feature layer | `embedding/config.json` |
| Effective network architecture | Each task's `model.py`, function `backbone()` |
| Full-data pretraining | `pretrain_data/config.json`, `engine.py` |
| Downstream training | Task-local `configs/downstream.json`, `training.py` |
| Source checkpoint and padding masks | Task-local `configs/pretraining_profile.json` |
| Classification augmentation/loss | `interaction/augmentation.py`, `epoch.py`, `losses.py` |
| Regression loss | `Affinity/training.py`, `losses.py` |
| Learning-rate schedule | Task-local `utils.py`, function `scheduler()` |
| MCTS / MD | `MCTS/config.json` / `MD/parameters/` |

Analysis of the supplied predictions and MD numerical tables runs directly after cloning. Training and model prediction require the external resources described above. The complete historical classification-pretraining entry, complete raw pretraining collection, final-table CI/input connection and complete structure/MD postprocessing resources are not all publicly packaged. Equal settings also do not guarantee bit-identical retraining across hardware and numerical environments.

Documentation checked on 2026-11-28. Organization follows the environment/data/training/inference approach used by [VideoMD](https://github.com/lmqfly/VideoMD), with additional examples from [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) and [scGPT](https://github.com/bowang-lab/scGPT).
