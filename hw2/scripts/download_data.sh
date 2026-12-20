#!/usr/bin/env bash
# Download and unpack the laion-small-clip dataset into hw2/data (skipped if already there).
set -euo pipefail

URL="https://storage.googleapis.com/ann-filtered-benchmark/datasets/laion-small-clip.tgz"
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data"
ARCHIVE="$DATA_DIR/laion-small-clip.tgz"

if [[ -f "$DATA_DIR/vectors.npy" ]]; then
    echo "Dataset is already in $DATA_DIR, nothing to download."
    exit 0
fi

mkdir -p "$DATA_DIR"
TMP_DIR="$(mktemp -d "$DATA_DIR/.unpack.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ ! -f "$ARCHIVE" ]]; then
    echo "Downloading $URL"
    curl --fail --location --retry 3 --output "$TMP_DIR/archive.part" "$URL"
    mv "$TMP_DIR/archive.part" "$ARCHIVE"
fi

# Unpack into a temporary directory first, so an interrupted run leaves no partial vectors.npy.
tar -xzf "$ARCHIVE" -C "$TMP_DIR"
for name in payloads.jsonl tests.jsonl vectors.npy; do
    find "$TMP_DIR" -type f -name "$name" -exec mv {} "$DATA_DIR/$name" \;
done
[[ -f "$DATA_DIR/vectors.npy" ]] || { echo "vectors.npy not found in the archive" >&2; exit 1; }
rm -f "$ARCHIVE"
echo "Dataset is ready in $DATA_DIR"
