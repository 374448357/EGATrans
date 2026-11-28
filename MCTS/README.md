# MCTS aptamer search

[中文](README_ZH.md) · [Environment and paths](../docs/SETUP.md)

Recovered from `NAMatch/experment/screen/mcts_screening.py`. `core.py`, `model.py`, `encoding.py` and `seed.py` preserve the original definitions; full originals and hashes are in `provenance/original/mcts/` and `provenance/remote_sources.json`. This is the project's historical attention-model screening implementation, not the AptaTrans baseline.

## Inputs and model identity

| Input | Contract |
|---|---|
| Checkpoint | External raw state dictionary; `config.json` records the recovered checkpoint SHA256. Architecture: six-channel aptamer input, 2560-channel protein features, d_model256, 3+3 transformer encoders, 8 heads, one sigmoid score. |
| Protein embedding | External `.pt` dictionary with `label` matching `--protein-id` and `representations[36]` of shape `[L,2560]`, finite and 1≤L≤1700. |
| Initial candidates | CSV column `Aptamer_Sequence`; CD4, HIV-RT, Thrombin and MS2CoatProtein inputs are included. Existing probability columns are not used as scores; all seeds are rescored. |
| Output | A **new** directory. Paths are explicit; no source-project installation or working-directory assumption is needed. |

This workflow uses **layer36 and the historical unmasked model**. The main classification/regression workflow uses **layer33 and its own checkpoints**. They are separate profiles and must not be mixed. Default checks reject unknown checkpoint/feature hashes. For an intentional new experiment with new/recomputed features, `--allow-unverified-assets` records the difference; it does not make the run a historical reproduction.

## Run

From the repository root, set the paths to your external assets and a new output directory:

```bash
export MCTS_CHECKPOINT=/path/to/screening/best_model.pt
export MCTS_EMBEDDINGS=/path/to/layer36_embeddings
export OUT=/path/to/new_runs

# Check files, hashes and initial CSV without loading the model or starting search.
bash scripts/mcts.sh --protein-id CD4 --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$MCTS_EMBEDDINGS/CD4.pt" --output "$OUT/cd4" --dry-run

# Real search. Use an allocated GPU for a full run.
bash scripts/mcts.sh --protein-id CD4 --checkpoint "$MCTS_CHECKPOINT" \
  --protein-embedding "$MCTS_EMBEDDINGS/CD4.pt" --output "$OUT/cd4" --device cuda
```

`python egatrans_pipeline.py mcts ...` and `python MCTS/run.py ...` are equivalent entry points. Default device is CPU. A bounded check can use `--iterations 1 --num-expand 2 --device cpu`; this is not a complete design experiment. Other targets are chosen explicitly with `--protein-id`, not an implicit loop with a first-target `break`.

To generate features for a **new** target, install `requirements-model.txt`, obtain the ESM2 t36/3B weight and contact-regression companion listed in `embedding/config.json`, then:

```bash
python MCTS/compute_embeddings.py --model "$ESM_MODEL" --fasta "$PROTEIN_FASTA" \
  --output "$OUT/new_layer36" --device cuda
```

FASTA identifiers become protein labels and filenames. This adapter accepts 1–1022 residues and rejects longer proteins instead of silently truncating. It exports `representations[36]`, not the main workflow's `representation`/layer33 layout. Newly generated tensors are not claimed byte-identical to the archived cache. Supply an initial CSV via `--initial-sequences` or explicitly choose `--random-initialization` when screening a new target.

## Preserved search settings and output

Defaults: seed9 (the checkpoint directory name42 is not the search seed), 5000 iterations, 10 children, UCT constant0.5, min/max length30/80, batch32. Substitution/insertion/deletion probabilities are0.50/0.35/0.15. Initial sequences are uppercased, U→T, non-ATCG symbols removed, and sequences shorter than30 discarded, preserving order. As in the original, existing seeds longer than80 are not truncated; the bounds apply to generated mutations. Use `--initial-sequences` to supply a desired seed set; duplicate initial rows are retained as in the source. Padding/masking and batch-dependent scoring are preserved, so changing batch size can change scores.

Outputs:

- `all_candidates.csv`: all unique evaluated sequences, ranked by model score.
- `top100.csv`: the top100, always saved for audit, including unsuccessful short runs.
- `qualified_top100.csv`: written only when at least10 top candidates have score **strictly greater** than0.95 (configurable flags retain source defaults).
- `run.json`: input hashes, parameters, environment versions, qualification status and best score.

Scores are model outputs, not experimentally measured affinities or calibrated success probabilities. The recovered `reference/` CSVs are historical artifacts with incomplete run metadata. This packaging has not regenerated those tables or established which paper panel they produced. The new wrapper fixes paths, explicit target selection, error handling and result retention; search/model function bodies are unchanged.

## Checks and resources

```bash
python -B checks/test_mcts.py
python -B checks/check_environment.py --scope mcts
```

Weights and feature tensors remain outside Git. Their identity is in `config.json`; public download URLs still need to be supplied. The independent layer36 extractor requires the large ESM model and has not been rerun as part of the CPU packaging checks.

The checkpoint hash identifies the file currently found at the path used by the recovered script. There is no archived run manifest proving it is the exact weight used for every saved historical result.
