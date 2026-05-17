#!/bin/bash
# Recombine split model chunks into weights/model.bin
# Usage: bash scripts/join_model.sh
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$PROJECT/weights/model.bin"

if [ -f "$OUTPUT" ]; then
    echo "model.bin already exists at $OUTPUT"
    echo "Remove it first if you want to re-join: rm $OUTPUT"
    exit 0
fi

echo "Joining model chunks into $OUTPUT ..."
cat "$PROJECT/weights/model.bin.part-"* > "$OUTPUT"
echo "Done. Model size: $(du -h "$OUTPUT" | cut -f1)"
