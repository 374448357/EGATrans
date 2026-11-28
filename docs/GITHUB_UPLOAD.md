# GitHub working-tree scope

[中文](GITHUB_UPLOAD_ZH.md)

Use the actual directory`/public/home/yangxing/code/EGATrans/`. The existing`.git` and origin remote are retained. Old worktree contents, including uncommitted changes and large assets, are preserved in an external backup under`Aptamer_Affinity/review/`; they are not nested in this repository.

No checkpoint, embedding cache, full MD binary or archive belongs in this tree. `.gitignore` prevents common weight/cache/run formats from future accidental addition. `.gitattributes` preserves hashed table/source bytes across platforms. The data and saved predictions are intentionally retained for reviewer verification.

Before your own commit, inspect`git status --short` and`git diff --stat`, and run`python checks/verify_repository.py`. This task does not run`git add`, create a commit or push to GitHub. Retired old model files will appear as deletions; their original versions remain in Git history and the external backup.
