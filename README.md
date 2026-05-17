# OpenCL Transformer Inference on Mobile GPUs

> 从零手写 OpenCL Kernel，在骁龙手机上跑 Transformer 模型推理

A learning-oriented project that implements a complete Transformer (encoder-decoder NMT)
inference engine using **hand-written OpenCL kernels**, optimized for Qualcomm Adreno
mobile GPUs. Every kernel, every layer, and every optimization is built step-by-step
with performance analysis and documentation.

**Model**: 12 encoder / 6 decoder Transformer, d_model=512, nhead=8, d_ff=2048, vocab=32002 (~80M params)
**Device**: Snapdragon 8 Gen 2 (Adreno 740), 6 CUs, OpenCL 3.0
**Performance**: 0.74s per forward pass (seq=32), ~51 tokens/s estimated generation throughput

---

## Quick Start

### Prerequisites

| Requirement | Notes |
|-------------|-------|
| Android NDK | r27+ recommended, used for cross-compilation |
| CMake | 3.10+ |
| ADB | Device connection |
| Android device | Qualcomm Adreno GPU with OpenCL 3.0 (Snapdragon 8 Gen 1/2/3, etc.) |
| Python 3 | For weight export (PyTorch + numpy) |

### Build & Run (60 seconds)

```bash
# 1. Join model file from chunks
bash scripts/join_model.sh
# This creates weights/model.bin (~366MB) from the split chunks

# 2. Push model to device
adb push weights/model.bin /data/local/tmp/learningCL/

# 3. Build for Android
mkdir -p build && cd build
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-21 \
    -DCMAKE_BUILD_TYPE=Release
cmake --build . --target t18_optimize

# 4. Push binary + run
adb push t18_optimize /data/local/tmp/learningCL/
adb shell "chmod +x /data/local/tmp/learningCL/t18_optimize"
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize 32"
```

Expected output: `Total inference: ~740 ms` (your device may vary)

### Run with Your Own Model

```bash
# Export PyTorch checkpoint to flat weights
python3 scripts/export_weights.py /path/to/checkpoint.pt --out_dir weights/

# The script exports ~260 .bin files + weights.map + model.bin (concatenated)

# Push model to device
adb push weights/model.bin /data/local/tmp/learningCL/

# Run with your model
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize 32"
```

---

## Project Structure

```
infer/
├── include/                    # Headers
│   ├── CL/                     # Khronos OpenCL headers (in-tree, no SDK needed)
│   ├── compat.h                # Cross-platform OpenCL abstraction (macOS 1.2 / Android 3.0)
│   ├── transformer.h           # Model config + utilities
│   └── transform_kernels.h     # Shared OpenCL kernel source strings
├── lib/                        # libOpenCL.so pulled from device
├── src/
│   ├── vec_add.c               # Hello World: vector addition
│   ├── 01_local_memory.c       # Local memory tiling
│   ├── 02_pipeline.c           # Multi-kernel pipeline
│   ├── 03_tuning.c             # Auto-tuning framework
│   ├── 04_int8_vs_fp16.c       # INT8 / FP16 precision comparison
│   └── transformer/
│       ├── 01_gemm.c           # Phase 1: Core primitives
│       ├── 02_elementwise.c    #   GEMM (naive→tiled→vec4), bias, ReLU, GELU
│       ├── 03_softmax.c        #   Softmax (3-pass vs fused)
│       ├── 04_layernorm.c      #   LayerNorm (3-pass vs fused)
│       ├── 05_linear.c         # Phase 2: Layer components
│       ├── 06_attention.c      #   Linear, Attention, MHA, FFN
│       ├── 07_mha.c            #
│       ├── 08_ffn.c            #
│       ├── 09_gemm_nt.c        # Phase 2b: Auxiliary modules
│       ├── 10_transpose.c      #   GEMM-NT, Transpose, Embedding, Mask ops
│       ├── 11_embedding.c      #
│       ├── 12_mask_ops.c       #
│       ├── 13_gemm_opt.c       # Phase 2c: GEMM optimization deep-dive
│       ├── 14_precision.c      #   FP32/FP16/INT8 precision analysis
│       ├── 15_gemm_v2.c        #   llama.cpp-style large tile experiment
│       ├── 16_assembly.c       # Phase 3: Full model assembly (baseline)
│       ├── 17_kv_cache.c       #   Incremental decoder with KV cache (partial)
│       └── 18_optimize.c       # Phase 4: Kernel caching optimization (37.5x)
├── scripts/
│   ├── run.sh                  # Build → push → run → pull workflow
│   ├── pull.sh                 # Pull result data from device
│   ├── export_weights.py       # PyTorch checkpoint → flat binary weights
│   ├── verify_accuracy.py      # OpenCL vs PyTorch accuracy comparison
│   └── debug_layers.py         # Per-layer PyTorch reference output
├── docs/                       # Documentation
│   ├── 00-overview.md          # OpenCL programming model overview
│   ├── 01-local-memory.md      # Local memory and tiling
│   ├── 02-pipeline.md          # Multi-kernel pipelining
│   ├── 03-tuning.md            # Auto-tuning methodology
│   ├── 04-int8-vs-fp16.md      # INT8 vs FP16 analysis
│   ├── device-comparison.md    # Adreno 830 vs 740 benchmarks
│   ├── phase1-baseline.md      # Phase 1: Core primitive performance
│   ├── phase2-gemm-optimization.md  # Phase 2: GEMM optimization journey
│   ├── phase3-precision.md     # Phase 3: FP32/FP16/INT8 comparison
│   ├── phase4-assembly-report.md    # Phase 4: Full model assembly & verification
│   └── phase4-optimization.md       # Phase 4: Kernel caching optimization
├── CMakeLists.txt
├── Makefile                    # Alternative build (macOS host OpenCL)
├── CLAUDE.md                   # Claude Code project instructions
└── README.md                   # This file
```

---

## Learning Path

This project is designed to be read **in order** — each file builds on the previous ones:

### Phase 1: Core Primitives (files 01-04)
Learn the fundamentals: GEMM tiling with local memory, vectorized loads (float4), workgroup size tuning, reduction for softmax/layernorm.

### Phase 2: Transformer Components (files 05-15)
Build each Transformer sub-component: Linear layer, scaled dot-product attention, multi-head attention (interleaved PyTorch layout), feed-forward network, embedding lookup, positional encoding, causal masking.

### Phase 3: Full Model Assembly (file 16)
Wire everything together: 12 encoder layers + 6 decoder layers, cross-attention, weight loading from PyTorch checkpoint, accuracy verification.

### Phase 4: Optimization (file 18)
Performance analysis reveals ~1,050 kernel compilations per forward pass (88% of time). A simple 11-entry kernel cache delivers **37.5x speedup** (27.8s → 0.74s).

---

## Performance

| Benchmark | Adreno 740 (6 CUs) | Adreno 830 (12 CUs) |
|-----------|-------------------|---------------------|
| GEMM peak (FP32) | 26.4 GFLOPS | 75.7 GFLOPS |
| GEMM peak (FP16) | 92.5 GFLOPS | — |
| Full model (seq=32, baseline) | 27.8s | — |
| Full model (seq=32, optimized) | **0.74s** | — |
| Est. generation throughput | ~51 tok/s | — |

See [device-comparison.md](docs/device-comparison.md) and [phase4-optimization.md](docs/phase4-optimization.md) for details.

---

## Key Technical Lessons

1. **Adreno GPUs are compile-bound, not compute-bound.** Each `clBuildProgram` costs 25-50ms. Caching 11 kernels eliminated 99% of compilation overhead.

2. **Small workgroups win on mobile.** llama.cpp-style 128-thread kernels achieve 0.16x the performance of simple 16-thread kernels on the Adreno 740 (6 CUs). Large workgroups need more parallel resources than mobile GPUs have.

3. **In-place GEMM is racy.** Writing GEMM output to the same buffer as input causes cross-workgroup race conditions. Always use separate output buffers.

4. **INT8 dot_product8 gives ~10% speedup** on this GPU. ALU is not the bottleneck — memory bandwidth and kernel launch overhead dominate.

5. **Weight layout matters.** PyTorch stores Linear weights as (out_features, in_features). For C = A × B GEMM, B must be (in_features, out_features). Always transpose and verify.

---

## Documentation Index

| Document | Content |
|----------|---------|
| [00-overview](docs/00-overview.md) | OpenCL programming model, core concepts |
| [01-local-memory](docs/01-local-memory.md) | Local memory tiling, workgroup design |
| [02-pipeline](docs/02-pipeline.md) | Multi-kernel pipelining, event dependencies |
| [03-tuning](docs/03-tuning.md) | Auto-tuning framework, tile size sweeps |
| [04-int8-vs-fp16](docs/04-int8-vs-fp16.md) | Mixed precision on Adreno GPUs |
| [device-comparison](docs/device-comparison.md) | Adreno 830 vs 740 benchmark comparison |
| [phase1-baseline](docs/phase1-baseline.md) | Core primitive performance (GEMM, softmax, layernorm) |
| [phase2-gemm-optimization](docs/phase2-gemm-optimization.md) | GEMM optimization deep-dive (tile sweeps, regTile, LM padding) |
| [phase3-precision](docs/phase3-precision.md) | FP32/FP16/INT8 precision and performance |
| [phase4-assembly-report](docs/phase4-assembly-report.md) | Full model assembly, 5 bugs found/fixed, accuracy verification |
| [phase4-optimization](docs/phase4-optimization.md) | Hotspot analysis, kernel caching, 37.5x speedup |

---

## FAQ

**Q: Do I need an OpenCL SDK to build?**
No. OpenCL headers (`include/CL/`) and the device's `libOpenCL.so` (`lib/`) are in-tree. You only need the Android NDK for cross-compilation.

**Q: Can I run this on a desktop GPU?**
The kernels are standard OpenCL 3.0 and should work on any OpenCL-capable GPU. Use `Makefile` for macOS builds (targets the host OpenCL framework). For Linux/Windows, minor path adjustments to `CMakeLists.txt` are needed.

**Q: How do I use my own trained model?**
Export your PyTorch checkpoint with `scripts/export_weights.py`. The script handles the required weight transposition. Your model must use `batch_first=True, norm_first=True` (PyTorch nn.Transformer defaults).

**Q: Why is my device slower than the reported numbers?**
Performance varies significantly by GPU. The Adreno 830 (12 CUs, Xiaomi 15) is ~3x faster than the Adreno 740 (6 CUs, Snapdragon 8 Gen 2) for GEMM. Check `docs/device-comparison.md`.

**Q: Does this support beam search?**
Not yet. The current implementation does teacher-forcing and greedy single-token generation. KV cache infrastructure is partially implemented in `17_kv_cache.c` (blocked by Adreno driver buffer limits).

---

## License

MIT — see [LICENSE](LICENSE) file.
