#!/usr/bin/env bash
# Run the whole homework: dataset, Qdrant and all the steps one after another.
# Ground truth is computed only if it is missing, the other steps are repeated on every run.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv sync --locked
./scripts/download_data.sh
./scripts/start_qdrant.sh
[[ -f results/ground_truth.jsonl ]] || uv run python -m hw3.ground_truth
for name in upload search crud filtered_search random_filters; do
    echo "== $name, $(date '+%F %T')"
    uv run python -m "hw3.$name"
done
echo "== done, $(date '+%F %T')"
wc -l results/*.jsonl
