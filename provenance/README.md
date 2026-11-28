# Provenance

[中文](README_ZH.md)

`original/` stores byte-preserved source snapshots; historical scheduler scripts are not portable entry points. `remote_sources.json`/`local_sources.json` list copied files present in this tree. `excluded_payloads.json` records assets deliberately left outside Git, not a request to download them.

`previous_archive_verification.json` and`original_export_README_ZH.md` are historical evidence from the earlier weight-inclusive delivery. They must not be read as a claim that this repository contains those weights. Current validation is`checks/repository_verification.json`. The root manifest protects current files; generated outputs are excluded.
