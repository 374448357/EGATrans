# Validation scope

`verify_repository.py` checks the asset manifest, syntax, documentation links, copied-source hashes and payload exclusions. It writes `repository_verification.json`, which is excluded from the content manifest because it is a generated check result.

`test_mcts.py` checks unchanged AST definitions against the archived originals, six-channel encoding, padding, mutation bounds, deterministic seeded search and initial-input validation. It uses a tiny synthetic scorer on CPU; its results are not scientific predictions.

`check_environment.py --scope model|analysis|mcts` imports the actual dependencies and prints version/location or a missing-package error. An import check is not a clean environment installation or a GPU check.

The completion verification additionally loads the recovered real screening checkpoint strictly and runs one iteration on each of four recovered target inputs with CPU/one thread, outside the source tree. See `completion_validation.json` for the recorded outcomes and validation limits. It does not repeat the full5000-iteration search, regenerate archived MCTS tables, retrain models, extract the large ESM features or run FoldX/MD.

The code-only release excludes all checkpoint binaries. `provenance/release_updates.json` records the final-model metadata and workbooks that superseded earlier copied exports; the checker verifies both the recorded original identity and the updated hash. Historical completion/deployment reports remain dated records, not proof of the current Git payload.
