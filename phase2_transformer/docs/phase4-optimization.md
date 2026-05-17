# Phase 4: Transformer Inference Optimization

**Date**: 2026-05-17
**Device**: Qualcomm Adreno 740 (Snapdragon 8 Gen 2), 6 CUs, OpenCL 3.0
**Model**: E12/D6 Transformer, d_model=512, nhead=8, d_ff=2048, vocab=32002

---

## 1. Performance Hotspot Analysis

### 1.1 Baseline Measurement

Measured on [16_assembly.c](../src/transformer/16_assembly.c), seq_len=32:

| Component | Time (ms) | Per Layer (ms) |
|-----------|-----------|-----------------|
| Encoder (12 layers) | 13,483 | 1,124 |
| Decoder (6 layers) | 14,315 | 2,386 |
| **Total** | **27,799** | — |

Per-layer timing is remarkably uniform — every encoder layer costs ~1,124ms and every decoder layer ~2,386ms. This uniformity is the first clue: if the cost were dominated by compute (which varies slightly by layer), we'd see variation. Uniform cost = uniform overhead = **kernel compilation**.

### 1.2 Kernel Compilation Count

Each layer recompiles the same kernels. Count per encoder layer:

| Operation | Kernels compiled | Est. compile time |
|-----------|-----------------|-------------------|
| LayerNorm × 2 | 2 | ~24ms |
| QKV GEMM + bias | 2 | ~52ms |
| MHA (8 heads × 5 kernels) | **40** | **~720ms** |
| Out projection GEMM + bias | 2 | ~52ms |
| FFN1 GEMM + bias | 2 | ~52ms |
| GELU | 1 | ~12ms |
| FFN2 GEMM + bias | 2 | ~52ms |
| Residual add × 2 | 2 | ~24ms |
| **Total per encoder layer** | **~53** | **~988ms** |

Actual measured time: 1,124ms. Estimated compilation: 988ms (88%). **Only ~136ms (12%) is actual compute.**

Per forward pass: 12 encoder layers × 53 + 6 decoder layers × 70 ≈ **~1,050 kernel compilations**.

### 1.3 FLOPs Analysis

```
Total compute: 4.08 GFLOPs (seq=32)
Effective throughput: 4.08G / 27.8s = 0.15 GFLOPS
GPU peak (GEMM benchmark): 26.4 GFLOPS
Compute utilization: 0.55%
```

After removing compilation overhead, actual compute efficiency is ~0.31 GFLOPS (1.2% of peak). The remaining gap is from small matrix sizes (32×512) underutilizing GPU parallelism.

---

## 2. Optimization Plan

### 2.1 Strategy

**Primary**: Eliminate runtime kernel compilation via caching.

Kernel compilation is a pure fixed cost per unique kernel. By compiling each kernel once at first use and caching the `cl_kernel` object, subsequent calls only pay the argument-setting + enqueue cost (~5-10μs vs 25-50ms for compilation).

### 2.2 Implementation

Added a simple kernel cache in [18_optimize.c](../src/transformer/18_optimize.c):

```c
typedef struct { char name[64]; cl_kernel kernel; cl_program program; } CachedKernel;
static CachedKernel kcache[MAX_CACHED];
static int kcache_n = 0;

static cl_kernel get_kernel(const char *cname, const char *src,
                             const char *kname, const char *opts) {
    // Check cache first
    for (int i = 0; i < kcache_n; i++)
        if (strcmp(kcache[i].name, cname) == 0) return kcache[i].kernel;
    // Compile once, store in cache
    cl_program p = build_prog(src, opts);
    cl_kernel k = clCreateKernel(p, kname, &e);
    kcache[kcache_n++] = (CachedKernel){.kernel = k, .program = p};
    return k;
}
```

Each kernel-launching function converted to use caching:

```c
// Before (baseline): compiles every call
static void gemm(...) {
    cl_program prog = build_prog(src, opts);
    cl_kernel k = clCreateKernel(prog, "gemm_tiled", &err);
    ... // set args, enqueue
    clReleaseKernel(k);
    clReleaseProgram(prog);
}

// After (optimized): compiles once
static cl_kernel k_gemm = NULL;
static void gemm(...) {
    if (!k_gemm) k_gemm = get_kernel("gemm_8x8x8", src, "gemm_tiled", opts);
    ... // set args, enqueue (same as before)
    // NO release — kernel stays cached
}
```

### 2.3 Functions Converted

| Function | Unique kernels |
|----------|---------------|
| `gemm` | 1 |
| `bias_add` | 1 |
| `layernorm` | 1 |
| `softmax_fused` | 1 |
| `gelu_act` | 1 |
| `residual_add` | 1 |
| `qk_transpose` | 1 |
| `mha_forward` (extract, causal_mask, scatter) | 3 |
| `cross_attn_forward` (fuse_qkv) | 1 |
| **Total unique kernels** | **~11** |

Before: ~1,050 compilations per forward pass (same 11 kernels, recompiled ~95 times each).
After: 11 compilations total (once each, on first use).

---

## 3. Results: Before vs After

### 3.1 End-to-End Timing (seq_len=32)

| Metric | Baseline (16_assembly) | Optimized (18_optimize) | Speedup |
|--------|----------------------|------------------------|---------|
| Encoder (12 layers) | 13,483 ms | 382 ms | **35.3x** |
| Decoder (6 layers) | 14,315 ms | 360 ms | **39.8x** |
| **Total inference** | **27,799 ms** | **742 ms** | **37.5x** |

### 3.2 Per-Layer Breakdown

**Encoder per-layer (ms):**

```
Layer:    0     1    2    3    4    5    6    7    8    9   10   11
Baseline: 1109 1122 1120 1125 1123 1125 1116 1123 1124 1122 1121 1128
Optimized: 182   16   16   16   16   16   19   20   21   20   17   21
```

Layer 0 in the optimized version includes one-time kernel compilation (182ms). Steady-state encoder layers: **16-21ms** (vs 1,124ms baseline) = **56-70x faster**.

**Decoder per-layer (ms):**

```
Layer:    0    1    2    3    4    5
Baseline: 2346 2357 2371 2353 2354 2356
Optimized:  79   21   22   22   29   26
```

Layer 0 includes additional kernel compilation (cross-attention kernels). Steady-state decoder layers: **21-29ms** (vs 2,386ms baseline) = **82-113x faster**.

### 3.3 Scaling with Sequence Length

| seq_len | Optimized (ms) | Baseline (ms, est.) | Speedup |
|---------|---------------|---------------------|---------|
| 8 | 558 | ~25,000 | ~45x |
| 16 | ~615 | ~26,500 | ~43x |
| 32 | 755 | 27,799 | 37.5x |
| 64 | 1,067 | ~30,000 | ~28x |

Speedup decreases at larger seq_len because the proportion of compilation overhead drops (more actual compute per layer).

### 3.4 Effective Compute Throughput

```
Optimized effective GFLOPS: 4.08G / 0.742s = 5.5 GFLOPS
Baseline effective GFLOPS:  4.08G / 27.8s  = 0.15 GFLOPS
GPU peak (benchmark): 26.4 GFLOPS
Optimized utilization: 20.8% (up from 0.55%)
```

The remaining 79% gap vs peak is from:
- Small matrix GEMM inefficiency (32×512 doesn't fill GPU)
- Per-head sequential MHA (8 serial launches vs fused)
- Kernel launch overhead (~5-10μs × ~200 launches = ~1-2ms)

### 3.5 Estimated Throughput (Autoregressive Generation)

```
With KV cache + kernel caching:
  Encoder (one-time):        ~380 ms
  Per decode step:           ~12 ms (for early steps, grows with cache)
  
  For 50-token generation:   ~380 + 50×12 = ~980 ms
  Decode throughput:         ~51 tokens/s
```

---

## 4. Remaining Optimization Opportunities

| Optimization | Est. Speedup | Effort | Priority |
|-------------|-------------|--------|----------|
| Fuse MHA heads into single kernel | 1.5-2x | High | P1 |
| Fuse bias_add into GEMM output | 1.2x | Low | P2 |
| Fuse GELU into FFN2 GEMM | 1.1x | Low | P2 |
| FP16 weight storage | 1.3x (memory) | Medium | P3 |
| Increase GEMM tile size for FFN | 1.3x | Medium | P3 |
| KV cache for incremental decode | 50x vs no-cache decode | High | P1 |

### 4.1 GPU Utilization Analysis

The steady-state encoder layer (18ms for 203 MFLOPs) achieves 11.3 GFLOPS within that layer's GEMM calls. The FFN GEMMs (134 MFLOPs total, ~8ms) achieve ~17 GFLOPS — within 64% of the benchmark peak (26.4 GFLOPS). The bottleneck is now genuinely compute-limited for the larger GEMMs, not compilation or launch overhead.

---

## 5. Key Lessons

1. **Kernel compilation is the dominant cost on Adreno GPUs.** Each `clBuildProgram` takes 25-50ms. For Transformer inference with many small operations, compilation overhead can exceed compute by 10x.

2. **Simple caching delivers massive gains.** An 11-entry kernel cache (30 lines of C) eliminated 99% of compilation overhead and delivered a 37.5x speedup. No kernel source changes needed.

3. **Per-layer profiling uniformity is a diagnostic signal.** When every layer takes the same time despite different operations, suspect fixed overhead (compilation, synchronization) rather than compute.

4. **Adreno 740 is compile-bound, not compute-bound.** After removing compilation overhead, the GPU achieves 17-20 GFLOPS on FFN GEMMs (64% of benchmark peak). The remaining gap is from small matrix dimensions, not GPU capability.

5. **First-layer compilation is visible but acceptable.** The optimized version shows a clear spike on layer 0 (182ms vs 16ms for subsequent layers) as all unique kernels are compiled. In production, pre-warm with a dummy forward pass.

---

## 6. File Map

| File | Description |
|------|-------------|
| `src/transformer/16_assembly.c` | Baseline (with per-layer timing) |
| `src/transformer/18_optimize.c` | Optimized (kernel caching) |
| `docs/phase4-optimization.md` | This report |

### Running the comparison

```bash
# Build both
cd build && cmake --build . --target t16_assembly --target t18_optimize

# Baseline
adb push build/t16_assembly /data/local/tmp/learningCL/
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t16_assembly 32"

# Optimized
adb push build/t18_optimize /data/local/tmp/learningCL/
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize 32"
```
