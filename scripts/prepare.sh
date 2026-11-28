#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "${1:-}" in
  pretraining) shift; entry=pretrain_data/prepare.py ;;
  aptadb) shift; entry=Affinity/build_review_table.py ;;
  *) echo 'Usage: bash scripts/prepare.sh {pretraining|aptadb} [--help or arguments]' >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -B "$repo/$entry" "$@"
