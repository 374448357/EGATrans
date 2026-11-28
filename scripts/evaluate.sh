#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "${1:-}" in
  predictions) shift; entry=analysis/metrics.py ;;
  tables) shift; entry=analysis/tables/run.py ;;
  *) echo 'Usage: bash scripts/evaluate.sh {predictions|tables} [--help or arguments]' >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -B "$repo/$entry" "$@"
