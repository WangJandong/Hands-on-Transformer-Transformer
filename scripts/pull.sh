#!/bin/bash
# Pull result data from device to local data/ directory
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${1:-/data/local/tmp/learningCL/result_1048576.csv}"
LOCAL="${2:-$PROJECT/data/$(basename "$REMOTE")}"

adb pull "$REMOTE" "$LOCAL" 2>/dev/null || {
    echo "ERROR: pull failed. Check remote path: $REMOTE"
    exit 1
}
echo "Saved: $LOCAL ($(wc -l < "$LOCAL") lines)"
