# EG-ATrans

[中文说明](README_ZH.md)

EG-ATrans provides protein–aptamer interaction classification and affinity prediction, together with energy pretraining, MCTS candidate search and molecular dynamics analysis.

For training from the beginning, follow Sections 1–7. With fitted downstream models, start with Sections 1, 3 and 6. To analyze the supplied results, use Sections 7 and 10.

Run commands in **Linux Bash**, including a VS Code Remote-SSH terminal, from the repository root. Replace `/data/...` with your local paths and use new output directories when repeating a run.

## 1. Installation

Use Python 3.12 and PyTorch 2.7.1. Training requires one visible CUDA GPU with at least 20 GiB free VRAM; prediction supports CPU. Install FoldX and GROMACS 2025.1 separately when running structural calculations.

```bash
git clone https://github.com/374448357/EGATrans.git
cd EGATrans
conda create -n egatrans python=3.12 -y
conda activate egatrans
python -m pip install -r requirements-model.txt -c constraints-tested.txt
```

For analysis of saved results only:

```bash
python -m pip install -r requirements-analysis.txt
```

## 2. Data preparation and FoldX

The two original workbooks are [AptaDB](data/aptadb.xlsx) (1,350 affinity records) and [Aptamer Base](data/aptamerbase.xlsx) (2,900 benchmark records). They retain the original file bytes. The two prediction workbooks are [AptaDB regression](results/aptadb_predictions.xlsx) (514 evaluated records) and [Aptamer Base classification](results/aptamerbase_predictions.xlsx) (2,900 records); the AptaDB workbook also records the 79 excluded study records. Predictions cover the evaluated study subsets, not every record in the original AptaDB snapshot.

Supplied classification splits are in `interaction/data/splits/`; regression splits are in `Affinity/data/splits/`. To train with these data, continue to Section 3.

The [FoldX workbook](data/aptadb_foldx/energy_results.xlsx) contains 55,040 saved scan records for 305 original AptaDB protein–aptamer sequence pairs, including 22 also found in Aptamer Base. All 305 source-matched pairs are included; the 1,095 random supplementary pairs are excluded. The [structures directory](data/aptadb_foldx/structures/) contains one original Chai model-index-0 CIF per pair (305 files). Match the prefix of `observation_id` before `:` to the CIF filename. These are the saved parent models; separate coordinates for every scan record are not included.

The workbook contains the recorded sequences and original FoldX total energies, without energy-difference columns, normalization or training labels. Scans include repeated reference evaluations and unchanged-base substitutions, so rows are calculation records rather than unique mutants.

- `observation_id`: parent identifier followed by the zero-based scan-record index.
- `TargetID`: protein target identifier.
- `Apta_index`: aptamer identifier.
- `Protein_seq`: input protein sequence.
- `original_sequence`: original database aptamer sequence.
- `mutant_sequence`: scan sequence label mapped onto the original input sequence.
- `Raw_mutant_total_energy`: mutant-complex total energy copied from the FoldX Raw output, in kcal/mol.
- `Raw_WT_total_energy`: corresponding WT-reference complex total energy from the same output, in kcal/mol.

Known limitation retained in this archive: 179 DNA pairs were submitted to Chai with an RNA type label. Their original model-index-0 CIFs contain `X` at T positions, and the saved FoldX WT structures omit those residues. All 305 pairs and their recorded energies are retained as generated; the sequence labels do not establish that the corresponding structures contain every original residue.

The five SELEX structures remain in [SELEX/structures/](SELEX/structures/).

For energy calculations from an existing structure, start with `pretrain_data/structure_tools/run.py`. Convert a complex CIF to PDB:

```bash
python pretrain_data/structure_tools/run.py cif-to-pdb \
  --input /data/complex.cif \
  --output generated/structure/complex.pdb
```

Run the FoldX RNA mutation scan with a currently valid FoldX installation:

```bash
python pretrain_data/structure_tools/run.py rna-scan \
  --input generated/structure/complex.pdb \
  --foldx /opt/foldx/foldx \
  --foldx-workdir /opt/foldx \
  --output generated/foldx_scan \
  --output-prefix 0
```

Scan outputs are saved in `generated/foldx_scan/`. Once the matching original mutation records, structures, FoldX Raw/Dif results and ipTM scores are available, prepare the energy labels:

```bash
python pretrain_data/prepare.py \
  --source /data/pretraining/mutations.csv \
  --chai-root /data/pretraining/chai \
  --benchmark-records /data/pretraining/benchmark_records \
  --output generated/pretraining_data
```

Training/validation tables are written to `generated/pretraining_data/inputs/`; `proteins.csv` feeds Section 3. The mutation CSV requires `TargetID`, `Apta_index`, `Protein_seq`, `inplaced_Sequence`, and `inplaced_energy`. `--benchmark-records` contains `classification_records.csv` and `regression_records.csv`. Under `--chai-root`, inputs are `chai1_in/{Apta_index}_{TargetID}`; each `outputs/{Apta_index}_{TargetID}/` contains `scores.model_idx_0.npz` and `0/{pred.pdb,Raw_0_pred.model_idx_0.fxout,Dif_0_pred.model_idx_0.fxout}`. This fixed full-data recipe expects 270,681 training and 67,100 validation labels; the public FoldX workbook is not that prepared input.

## 3. Protein features

Use `embedding/compute.py` to extract ESM2 layer-33 features for the main model. Prepare the ESM model and its `esm2_t36_3B_UR50D-contact-regression.pt` companion in the same directory.

Extract features for the supplied downstream data:

```bash
python embedding/compute.py \
  --model /data/esm/esm2_t36_3B_UR50D.pt \
  --proteins embedding/proteins.csv \
  --output generated/downstream_features \
  --device cuda
```

For a new pretraining run, also extract features for the protein list generated in Section 2:

```bash
python embedding/compute.py \
  --model /data/esm/esm2_t36_3B_UR50D.pt \
  --proteins generated/pretraining_data/proteins.csv \
  --output generated/pretraining_features \
  --device cuda
```

Pass the output directory's `features.json` to subsequent `--features` arguments. Keep this index together with its feature tensors.

## 4. Energy pretraining

The entry is `pretrain_data/run.py`, which reads the prepared energy labels and protein features:

```bash
python pretrain_data/run.py \
  --inputs generated/pretraining_data/inputs \
  --features generated/pretraining_features/features.json \
  --output generated/pretraining_run
```

Settings are in `pretrain_data/config.json`; checkpoints and training records are saved under `generated/pretraining_run/`. This entry executes the full-data recipe, whose new epoch-10 model can be transferred to regression. The reference classifier uses the historical subset model at `checkpoints/pretraining/classification_pre50.pt`.

## 5. Downstream fine-tuning

### Train classification with the supplied data

Run `interaction/run.py` to read the requested fold from `interaction/data/splits/`:

```bash
for fold in 0 1 2 3 4; do
  python interaction/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained checkpoints/pretraining/classification_pre50.pt \
    --output "generated/training/classification_fold${fold}" || break
done
```

### Train regression with the supplied data

Run `Affinity/run.py` to read the requested fold from `Affinity/data/splits/`:

```bash
for fold in 0 1 2 3 4; do
  python Affinity/run.py \
    --fold "$fold" \
    --features generated/downstream_features/features.json \
    --pretrained checkpoints/pretraining/regression_pre10.pt \
    --output "generated/training/regression_fold${fold}" || break
done
```

To use the new pretraining run from Section 4, replace regression's `--pretrained ...` with `--pretraining-run generated/pretraining_run`. Omit pretraining arguments to train a randomly initialized task network.

The loops run five folds sequentially; use `for fold in 0` to run only the first fold. Training settings are in each task's `configs/downstream.json`. The selected model is saved as `test_selected_all_epoch_best.pt`. The current implementation retains the historical test-metric checkpoint-selection rule.

### Use your own data

Use the same `interaction/run.py` or `Affinity/run.py` entry. In a separate repository copy, prepare and replace the corresponding `data/splits/` train/test CSVs following the the existing split format, and update the replaced files' SHA256 values in that task's `data_manifest.json`. Extract features from your own protein list using Section 3, then pass the new `features.json` to the training command. Required training fields are `original_row_index`, `Sequence`, `Protein_seq`, `embedding_key`, and `y`; `embedding_key` is SHA256 of the uppercase protein sequence. Classification `y` is 0/1; regression `y` is the intended affinity target. Retain the existing column layout when replacing data.

If you replace only one fold, run only that fold. There is currently no general `--data` argument or automatic split generation for a new dataset.

## 6. Prediction

After training, use the corresponding task's `predict.py` with `--run-dir` pointing to the completed training directory.

Classification:

```bash
for fold in 0 1 2 3 4; do
  python interaction/predict.py \
    --fold "$fold" \
    --run-dir "generated/training/classification_fold${fold}" \
    --features generated/downstream_features/features.json \
    --output "generated/predictions/classification_fold${fold}.csv" \
    --device cuda || break
done
```

Regression:

```bash
for fold in 0 1 2 3 4; do
  python Affinity/predict.py \
    --fold "$fold" \
    --run-dir "generated/training/regression_fold${fold}" \
    --features generated/downstream_features/features.json \
    --output "generated/predictions/regression_fold${fold}.csv" \
    --device cuda || break
done
```

To predict directly with the reference fitted models, replace the `--run-dir ...` line in each loop with `--checkpoint-dir checkpoints`; training can then be skipped. These load `checkpoints/classification/fold0_best_auc.pth` through `fold4_best_auc.pth`, or `checkpoints/regression/fold0_best_rmse.pth` through `fold4_best_rmse.pth`. Use `--device cpu` for CPU prediction.

Predictions are written to the specified CSV. Each entry reads its task's corresponding test split; run within your prepared repository copy when using your own data.

## 7. Evaluation

Use `analysis/metrics.py`. After predicting all five folds, calculate classification and regression metrics separately:

```bash
python analysis/metrics.py --task classification \
  --predictions generated/predictions/classification_fold*.csv \
  --output generated/metrics/classification
```

```bash
python analysis/metrics.py --task regression \
  --predictions generated/predictions/regression_fold*.csv \
  --output generated/metrics/regression
```

To evaluate predictions already supplied in the repository:

```bash
python analysis/metrics.py --task classification \
  --predictions results/aptamerbase_predictions.xlsx \
  --output generated/saved_classification_metrics

python analysis/metrics.py --task regression \
  --predictions results/aptadb_predictions.xlsx \
  --output generated/saved_regression_metrics
```

Outputs include fold metrics and, when all five folds are present, their mean and sample SD. These commands do not regenerate 95% confidence intervals. The two released prediction workbooks are in `results/`; newly generated predictions can still be supplied as CSV.

## 8. MCTS candidate search

Use `MCTS/run.py` with its separate screening checkpoint and layer-36 protein embeddings. Initial candidates are in `MCTS/inputs/`.

For CD4:

```bash
python MCTS/run.py \
  --protein-id CD4 \
  --checkpoint /data/mcts/best_model.pt \
  --protein-embedding /data/mcts/CD4.pt \
  --output generated/mcts_cd4 \
  --device cuda
```

Candidates are written to `generated/mcts_cd4/all_candidates.csv` and `top100.csv`. For a new target, use a FASTA record named `my_target` and an initial CSV with column `Aptamer_Sequence`:

```bash
python MCTS/compute_embeddings.py --model /data/esm/esm2_t36_3B_UR50D.pt   --fasta /data/my_target.fasta --output generated/mcts_features --device cuda
python MCTS/run.py --protein-id my_target --checkpoint /data/mcts/best_model.pt   --protein-embedding generated/mcts_features/my_target.pt   --initial-sequences /data/my_target_seeds.csv --allow-unverified-assets   --output generated/mcts_my_target --device cuda
```


## 9. Molecular dynamics

Use `MD/run.py` with `/data/md/systems/apt1..5/` containing each minimized `em.gro`, `mole.top`, required `.itp` files and `index.ndx`, plus `/data/md/forcefield/amber99sb-ildn.ff/`. Expected resource identities are in `MD/external_resources.json`.

Inspect the command plan for candidate 1, replicate 1:

```bash
python MD/run.py \
  --apt 1 --rep 1 \
  --resources /data/md \
  --output generated/md_apt1_rep01
```

Append `--execute` to start the simulation. `--apt` selects the candidate and `--rep` the replicate. Simulation parameters are in `MD/parameters/`.

## 10. Plotting

Plot the predictions generated in Section 6:

```bash
python analysis/reproduce.py \
  --classification-predictions generated/predictions/classification_fold*.csv \
  --regression-predictions generated/predictions/regression_fold*.csv \
  --output generated/prediction_figures
```

Both tasks require all five folds. The MD panels in this command use the bundled numerical results.

Plot the supplied predictions and MD numerical results:

```bash
python analysis/reproduce.py --output generated/summary_figures
```

Run the manuscript scripts in figure order:

```bash
python plotting/fig2_regression.py
python plotting/fig3_ablation.py
python plotting/fig4_selex.py
python plotting/fig5_md.py
```

Manuscript figure scripts require their external source data. Set `DATA_ROOT` at the top of each script before running it. Figures are written to `plotting/generated/fig2/` through `fig5/`.

Use `python path/to/script.py --help` to inspect a command-line entry's arguments.
