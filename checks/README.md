# Optional checks

These scripts verify the runnable repository; they are not required by training or inference.

- `python checks/check_environment.py --scope model` checks installed dependencies. Use `--scope analysis` or `--scope mcts` for a narrower check.
- `python checks/test_mcts.py` runs CPU tests for encoding/padding, mutation length limits, deterministic seeded search and invalid inputs. It uses a small synthetic scorer, not scientific predictions.
- `python checks/verify_repository.py` checks file hashes, Python syntax, documentation links, checkpoint metadata and exclusion of model binaries. Its generated JSON report stays local and is ignored by Git.

Historical deployment reports and duplicate source archives are not included. The retained checks do not retrain models or establish end-to-end scientific reproduction.
