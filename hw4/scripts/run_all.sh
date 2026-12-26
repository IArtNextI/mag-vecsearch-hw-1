#!/usr/bin/env bash
# Run the whole homework: dataset, models, Qdrant and all the steps one after another.
# Usage: ./scripts/run_all.sh [cpu|gpu]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

extra="${1:-cpu}"
uv sync --locked --extra "$extra"
./scripts/start_qdrant.sh
for name in download sparse_upload sparse_search hybrid_upload hybrid_search \
    final_upload final_experiments final_search; do
    echo "== $name, $(date '+%F %T')"
    uv run --no-sync python -m "hw4.$name"
done
echo "== done, $(date '+%F %T')"
