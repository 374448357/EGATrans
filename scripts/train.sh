#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "${1:-}" in
  classification) shift; entry=interaction/run.py ;;
  regression) shift; entry=Affinity/run.py ;;
  *) echo 'Usage: bash scripts/train.sh {classification|regression} [--help or arguments]' >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -B "$repo/$entry" "$@"
