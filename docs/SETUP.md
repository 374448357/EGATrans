# Environment and path setup

[中文](SETUP_ZH.md)

## Install

From the repository root, create an isolated environment:

```bash
conda env create -f environment.yml
conda activate egatrans
export PYTHONNOUSERSITE=1
python -B checks/check_environment.py --scope model
```

Alternatively, use Python3.12 in your own environment and run `python -m pip install -r requirements-model.txt -c constraints-tested.txt`. For MCTS with existing tensors only, use `requirements-mcts.txt`; for saved prediction statistics, use `requirements-analysis.txt`. Generating ESM features needs the full model dependencies. FoldX wrappers need `requirements-structure.txt` plus a separately obtained FoldX executable and its resource directory. FoldX/Chai/MD software and their model weights are not installed by pip requirements here.

`constraints-tested.txt` records versions observed during the server checks, including the matched torch2.7.1/torchvision0.22.1 pair. It is not a complete dependency lock or a claim of a clean installation test. The inspected server used Python3.12.12 and CUDA12.6 wheels, with some packages coming from user site-packages. `openpyxl` was missing there; it is explicitly required for the XLSX inputs. `PYTHONNOUSERSITE=1` prevents accidental mixing **after** you install a complete independent environment; do not set it on the old mixed environment and expect its user packages to remain visible. CPU checks do not establish GPU driver compatibility.

## Paths

All new entry points accept explicit external file paths and write to new output locations. No weights/tensors are copied into Git. Start from the repository root for the documented shell commands; `scripts/*.sh` locate Python entry points relative to themselves and honor `PYTHON`.

| Variable / argument | Purpose |
|---|---|
| `PYTHON` | Optional interpreter override for shell wrappers |
| `OUT` | Your new output root, preferably outside the repository |
| `ESM_MODEL` | ESM2 t36/3B weight; contact-regression file must be adjacent |
| `--features` | Main workflow layer33 `features.json` |
| `MCTS_CHECKPOINT` | Historical screening weight, separate from main fold models |
| `MCTS_EMBEDDINGS` | MCTS layer36 tensors with protein-name filenames |
| `--foldx`, `--foldx-workdir` | FoldX executable and auxiliary resource directory |

Historical absolute paths in `provenance/`, recorded metadata and the four original structure scripts are source evidence; they are not active dependencies of the new CLI. Use the portable [structure wrapper](../pretrain_data/structure_tools/README.md). `local_config/` is ignored by Git for machine-specific configuration and must not be used as a public dependency.

## Verify without training

```bash
python -B checks/verify_repository.py
python -B checks/test_mcts.py
python MCTS/run.py --help
python pretrain_data/structure_tools/run.py --help
```

MCTS dry-run additionally verifies supplied asset hashes and parses seeds. Actual one-iteration inference is a distinct check. The pretraining/downstream dry-runs check interfaces and configuration, not a completed training run. See [resource availability](AVAILABILITY.md) for external data and weights still awaiting public distribution.
