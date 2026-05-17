# 阶段四：Transformer 推理性能优化

**日期**: 2026-05-17
**设备**: Qualcomm Adreno 740（骁龙 8 Gen 2），6 CU，OpenCL 3.0
**模型**: E12/D6 Transformer，d_model=512，nhead=8，d_ff=2048，vocab=32002

---

## 1. 性能热点分析

### 1.1 基线测量

在 [16_assembly.c](../16_assembly.c) 上测量，seq_len=32：

| 组件 | 时间 (ms) | 每层 (ms) |
|------|----------|----------|
| 编码器（12 层） | 13,483 | 1,124 |
| 解码器（6 层） | 14,315 | 2,386 |
| **总计** | **27,799** | — |

逐层时间极其均匀——每个编码器层约 1,124ms，每个解码器层约 2,386ms。
这种均匀性是第一条线索：如果时间主要由计算主导（各层略有不同），应该看到差异。均匀的时间 = 均匀的开销 = **kernel 编译**。

### 1.2 Kernel 编译次数统计

每层重复编译相同的 kernel。每个编码器层的 kernel 编译次数统计：

| 操作 | 编译 kernel 数 | 预估编译时间 |
|------|--------------|-------------|
| LayerNorm × 2 | 2 | ~24ms |
| QKV GEMM + bias | 2 | ~52ms |
| MHA（8 heads × 5 kernel） | **40** | **~720ms** |
| 输出投影 GEMM + bias | 2 | ~52ms |
| FFN1 GEMM + bias | 2 | ~52ms |
| GELU | 1 | ~12ms |
| FFN2 GEMM + bias | 2 | ~52ms |
| 残差连接 × 2 | 2 | ~24ms |
| **每编码器层总计** | **~53** | **~988ms** |

实际测量时间：1,124ms。预估编译时间：988ms（88%）。**只有约 136ms（12%）是真正的计算。**

每次前向传播：12 个编码器层 × 53 + 6 个解码器层 × 70 ≈ **约 1050 次 kernel 编译**。

### 1.3 FLOPs 分析

```
总计算量：4.08 GFLOPs (seq=32)
有效吞吐：4.08G / 27.8s = 0.15 GFLOPS
GPU 峰值（GEMM 基准）：26.4 GFLOPS
计算利用率：0.55%
```

去掉编译开销后，实际计算效率约 0.31 GFLOPS（峰值的 1.2%）。剩余差距来自小矩阵尺寸（32×512）未能充分利用 GPU 并行性。

---

## 2. 优化方案

### 2.1 策略

**主要手段**：通过缓存消除运行时 kernel 编译。

Kernel 编译是每个独立 kernel 的纯固定成本。每个 kernel 第一次使用时编译一次并缓存 `cl_kernel` 对象，后续调用只需付出设置参数 + 入队的成本（约 5-10μs vs 编译的 25-50ms）。

### 2.2 实现

在 [18_optimize.c](../18_optimize.c) 中添加了一个简单的 kernel 缓存：

```c
typedef struct { char name[64]; cl_kernel kernel; cl_program program; } CachedKernel;
static CachedKernel kcache[MAX_CACHED];
static int kcache_n = 0;

static cl_kernel get_kernel(const char *cname, const char *src,
                             const char *kname, const char *opts) {
    // 先查缓存
    for (int i = 0; i < kcache_n; i++)
        if (strcmp(kcache[i].name, cname) == 0) return kcache[i].kernel;
    // 编译一次，存入缓存
    cl_program p = build_prog(src, opts);
    cl_kernel k = clCreateKernel(p, kname, &e);
    kcache[kcache_n++] = (CachedKernel){.kernel = k, .program = p};
    return k;
}
```

每个启动 kernel 的函数都改为使用缓存：

```c
// 优化前（baseline）：每次调用都编译
static void gemm(...) {
    cl_program prog = build_prog(src, opts);
    cl_kernel k = clCreateKernel(prog, "gemm_tiled", &err);
    ... // 设置参数、入队
    clReleaseKernel(k);
    clReleaseProgram(prog);
}

// 优化后：只编译一次
static cl_kernel k_gemm = NULL;
static void gemm(...) {
    if (!k_gemm) k_gemm = get_kernel("gemm_8x8x8", src, "gemm_tiled", opts);
    ... // 设置参数、入队（和之前完全相同）
    // 不释放——kernel 保持缓存
}
```

### 2.3 转换的函数

| 函数 | 独立 kernel 数 |
|------|--------------|
| `gemm` | 1 |
| `bias_add` | 1 |
| `layernorm` | 1 |
| `softmax_fused` | 1 |
| `gelu_act` | 1 |
| `residual_add` | 1 |
| `qk_transpose` | 1 |
| `mha_forward`（extract、causal_mask、scatter） | 3 |
| `cross_attn_forward`（fuse_qkv） | 1 |
| **独立 kernel 总数** | **~11** |

优化前：每次前向传播约 1050 次编译（同样 11 个 kernel，每个重复编译约 95 次）。
优化后：共 11 次编译（每个一次，首次使用时）。

---

## 3. 结果：优化前后对比

### 3.1 端到端时间（seq_len=32）

| 指标 | 基线 (16_assembly) | 优化后 (18_optimize) | 加速比 |
|------|-------------------|---------------------|--------|
| 编码器（12 层） | 13,483 ms | 382 ms | **35.3x** |
| 解码器（6 层） | 14,315 ms | 360 ms | **39.8x** |
| **总推理时间** | **27,799 ms** | **742 ms** | **37.5x** |

### 3.2 逐层分解

**编码器每层（ms）：**

```
层：      0    1    2    3    4    5    6    7    8    9   10   11
基线：   1109 1122 1120 1125 1123 1125 1116 1123 1124 1122 1121 1128
优化后：  182   16   16   16   16   16   19   20   21   20   17   21
```

优化版的第 0 层包含一次性 kernel 编译（182ms）。稳态编码器层：**16-21ms**（对比基线 1,124ms）= **56-70 倍加速**。

**解码器每层（ms）：**

```
层：      0    1    2    3    4    5
基线：   2346 2357 2371 2353 2354 2356
优化后：   79   21   22   22   29   26
```

第 0 层包含额外的 kernel 编译（cross-attention kernel）。稳态解码器层：**21-29ms**（对比基线 2,386ms）= **82-113 倍加速**。

### 3.3 不同序列长度的扩展性

| seq_len | 优化后 (ms) | 基线 (ms, 预估) | 加速比 |
|---------|------------|----------------|--------|
| 8 | 558 | ~25,000 | ~45x |
| 16 | ~615 | ~26,500 | ~43x |
| 32 | 755 | 27,799 | 37.5x |
| 64 | 1,067 | ~30,000 | ~28x |

更大 seq_len 时加速比下降，因为编译开销占比下降（实际计算更多）。

### 3.4 有效计算吞吐

```
优化后有效 GFLOPS：4.08G / 0.742s = 5.5 GFLOPS
基线有效 GFLOPS：  4.08G / 27.8s  = 0.15 GFLOPS
GPU 峰值（基准）：26.4 GFLOPS
优化后利用率：20.8%（从 0.55% 提升）
```

剩余 79% 对比峰值的差距来自：
- 小矩阵 GEMM 效率低（32×512 填不满 GPU）
- 逐头串行 MHA（8 次串行启动 vs 融合）
- Kernel 启动开销（约 5-10μs × ~200 次启动 = ~1-2ms）

### 3.5 预估生成吞吐（自回归生成）

```
配合 KV cache + kernel 缓存：
  编码器（一次性）：      ~380 ms
  每解码步：              ~12 ms（早期步骤，随 cache 增长）
  
  生成 50 个 token：       ~380 + 50×12 = ~980 ms
  解码吞吐：              ~51 tokens/s
```

---

## 4. 剩余优化机会

| 优化项 | 预估加速 | 工作量 | 优先级 |
|--------|---------|--------|--------|
| 将 MHA head 融合为单个 kernel | 1.5-2x | 高 | P1 |
| 将 bias_add 融合到 GEMM 输出 | 1.2x | 低 | P2 |
| 将 GELU 融合到 FFN2 GEMM | 1.1x | 低 | P2 |
| FP16 权重存储 | 1.3x（内存） | 中 | P3 |
| 增大 FFN 的 GEMM tile 尺寸 | 1.3x | 中 | P3 |
| KV cache 增量解码 | vs 无 cache 解码 50x | 高 | P1 |

### 4.1 GPU 利用率分析

稳态编码器层（18ms 完成 203 MFLOPs）在该层的 GEMM 调用中达到 11.3 GFLOPS。
FFN GEMM（共 134 MFLOPs，约 8ms）达到约 17 GFLOPS——在基准峰值（26.4 GFLOPS）的 64% 以内。
对于较大的 GEMM，瓶颈现在真正是计算受限，而非编译或启动开销。

---

## 5. 关键经验

1. **Kernel 编译是 Adreno GPU 上的主要成本。** 每次 `clBuildProgram` 花费 25-50ms。对于有许多小操作的 Transformer 推理，编译开销可能超过计算的 10 倍。

2. **简单缓存带来巨大收益。** 一个 11 条目的 kernel 缓存（30 行 C 代码）消除了 99% 的编译开销，带来 37.5 倍加速。无需改动任何 kernel 源码。

3. **逐层 profiling 的均匀性是诊断信号。** 当每层花费相同时间而操作不同时，应该怀疑是固定开销（编译、同步），而非计算。

4. **Adreno 740 是编译密集型，不是计算密集型。** 移除编译开销后，GPU 在 FFN GEMM 上达到 17-20 GFLOPS（基准峰值的 64%）。剩余差距来自小矩阵维度，而非 GPU 能力。

5. **第一层编译开销可见但可接受。** 优化版在第 0 层有明显峰值（182ms vs 后续层的 16ms），因为所有独立 kernel 都在此时编译。生产环境中可用一次虚拟前向传播做预热。

---

## 6. 文件索引

| 文件 | 说明 |
|------|------|
| `phase2_transformer/16_assembly.c` | 基线（含逐层计时） |
| `phase2_transformer/18_optimize.c` | 优化版（kernel 缓存） |
| `phase2_transformer/docs/phase4-optimization.md` | 本报告 |

### 运行对比

```bash
# 编译两个版本
cd build && cmake --build . --target t16_assembly --target t18_optimize

# 基线
adb push build/t16_assembly /data/local/tmp/learningCL/
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t16_assembly 32"

# 优化版
adb push build/t18_optimize /data/local/tmp/learningCL/
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize 32"
```
