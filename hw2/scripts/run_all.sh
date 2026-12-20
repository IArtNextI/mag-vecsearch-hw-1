#!/usr/bin/env bash
# Run the whole homework: dataset, ground truth and the three benchmarks, one after another.
# Finished steps are skipped, so an interrupted run can be continued by starting it again.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv sync --locked
./scripts/download_data.sh
[[ -f results/ground_truth.jsonl ]] || uv run python -m hw2.ground_truth
for name in annoy ivfpq hnsw; do
    echo "== $name, $(date '+%F %T')"
    uv run python -m "hw2.${name}_bench"
done
echo "== done, $(date '+%F %T')"
wc -l results/*_results.jsonl
