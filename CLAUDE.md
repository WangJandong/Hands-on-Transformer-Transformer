# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

OpenCL GPU compute project: hand-written Transformer inference on Qualcomm Adreno mobile GPUs. The workflow is: write kernel code locally → cross-compile to ARM64 Android via NDK → push/run on device over ADB → pull result data back for analysis on the host.

Primary target: Motorola XT2301-5 (Snapdragon 8 Gen 2 / Adreno 740 / 6 CUs).

See [README.md](README.md) for project overview and quick start.

## Build and run

```bash
# Full workflow: build → push → run → pull results
bash scripts/run.sh [N]

# Manual build only
mkdir -p build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
         -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-21 \
         -DCMAKE_BUILD_TYPE=Release
cmake --build .

# Run on device manually
adb push build/vec_add /data/local/tmp/learningCL/ && adb shell "chmod +x /data/local/tmp/learningCL/vec_add"
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/vec_add [N] [/data/local/tmp/learningCL/result.csv]"

# Pull data
bash scripts/pull.sh [/data/local/tmp/learningCL/result.csv] [local_path.csv]
```

## Project structure

```
phase1_opencl/              # Phase 1: OpenCL Basics (5 programs)
phase2_transformer/         # Phase 2: Transformer Inference (18 programs)
  include/                  #   Transformer-specific headers
  scripts/                  #   Python tooling + shell scripts
  weights/                  #   Model weights (git chunks)
  docs/                     #   Phase 2 documentation
include/                    # Shared: CL headers + compat.h
lib/                        # Shared: libOpenCL.so
```

- **Self-contained**: `include/CL/` (Khronos headers) and `lib/libOpenCL.so` (pulled from device) are in-tree. No system OpenCL SDK needed.
- **CMakeLists.txt** targets OpenCL 3.0 (`CL_TARGET_OPENCL_VERSION=300`).
- **NDK required**: Uses API 21 (arm64-v8a).
- **Kernel source** is embedded as a C string in each source file, not loaded from `.cl` files.
- **Output format**: stdout includes a `--- JSON ---` marker line for machine parsing.

## Adding a new program

1. Copy an existing file in `phase1_opencl/` or `phase2_transformer/`
2. Add `add_executable(name path/to/file.c)` + `target_link_libraries(name OpenCL)` to `CMakeLists.txt`

## Device reference

### Primary device (current)

| Item | Detail |
|------|--------|
| Model | Motorola XT2301-5 |
| Chip | Snapdragon 8 Gen 2 |
| GPU | Qualcomm Adreno 740 |
| OpenCL | 3.0 Adreno(TM) 740 |
| Compute units | 6 |
| Max workgroup | 1024 |
| Global memory | 5.5 GB |
| FP16 | `cl_khr_fp16` supported |
| INT8 dot | `cl_qcom_dot_product8` supported |
| ADB serial | `ZY22GCD284` |

### Secondary device (previous)

| Item | Detail |
|------|--------|
| Model | Xiaomi 15 (24129PN74C) |
| GPU | Qualcomm Adreno 830 |
| Compute units | 12 |
| Global memory | ~5.4 GB |
| ADB serial | `8d1292c6` |

### Performance comparison

See `docs/device-comparison.md` for detailed benchmarks.
Quick reference (GEMM best, FP32):

| GPU | GFLOPS | CUs | GFLOPS/CU |
|-----|--------|-----|-----------|
| Adreno 830 | 75.7 | 12 | 6.3 |
| Adreno 740 | 26.4 | 6 | 4.4 |
