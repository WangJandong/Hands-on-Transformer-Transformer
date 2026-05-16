#!/bin/bash
# Build, push, run on device, pull data back
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
BINARY="vec_add"
REMOTE_DIR="/data/local/tmp/learningCL"
N="${1:-1048576}"
OUT="$PROJECT/data/output_${N}.csv"

# Auto-detect NDK
if [ -n "${NDK:-}" ]; then
    NDK_DIR="$NDK"
elif [ -d "$HOME/Library/Android/sdk/ndk" ]; then
    NDK_DIR=$(ls -d "$HOME/Library/Android/sdk/ndk/"*/ 2>/dev/null | sort -V | tail -1)
elif ls /tmp/ndk-mount/AndroidNDK*.app/Contents/NDK >/dev/null 2>&1; then
    NDK_DIR=$(ls -d /tmp/ndk-mount/AndroidNDK*.app/Contents/NDK | head -1)
else
    echo "ERROR: NDK not found. Set NDK env var or install:"
    echo "  sdkmanager --install 'ndk;27.2.12479018'"
    exit 1
fi

TOOLCHAIN="$NDK_DIR/build/cmake/android.toolchain.cmake"
if [ ! -f "$TOOLCHAIN" ]; then
    echo "ERROR: toolchain not found: $TOOLCHAIN"
    exit 1
fi
echo "NDK: $NDK_DIR"

# Build
echo ""
echo "=== Build ==="
mkdir -p "$PROJECT/build" && cd "$PROJECT/build"
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-21 \
    -DCMAKE_BUILD_TYPE=Release 2>&1 | grep -v 'CMake Deprecation'
cmake --build . 2>&1

# Push
echo ""
echo "=== Push ==="
adb shell "mkdir -p $REMOTE_DIR"
adb push "$PROJECT/build/$BINARY" "$REMOTE_DIR/$BINARY"
adb shell "chmod +x $REMOTE_DIR/$BINARY"

# Run
echo ""
echo "=== Run ==="
REMOTE_OUT="$REMOTE_DIR/result_${N}.csv"
adb shell "LD_LIBRARY_PATH=/vendor/lib64 $REMOTE_DIR/$BINARY $N $REMOTE_OUT"

# Pull
echo ""
echo "=== Pull ==="
adb pull "$REMOTE_OUT" "$OUT" 2>/dev/null && \
    echo "Saved: $OUT ($(wc -l < "$OUT") lines)" || \
    echo "No data file to pull"

echo ""
echo "=== Done ==="
