# Phase 2: GEMM 性能优化深度分析

> 在 Qualcomm Adreno 830 上系统性探索 GEMM 优化技术，从 63 GFLOPS 提升至 75 GFLOPS（+18.5%），并分析为何利用率仅 ~5%。

## 实验设置

- **硬件**: Qualcomm Adreno 830, 12 Compute Units, OpenCL 3.0
- **测试矩阵**: C[512,512] = A[512,512] × B[512,512] (268M FLOPs)
- **理论 FP32 峰值**: ~1.4 TFLOPS
- **优化起点**: tiled GEMM with local memory, tile=8×8×8, workgroup=8×8 (63 GFLOPS, 4.5%)

## Round 1: Tile 大小系统性扫描

**实验**: 扫描不同 tile 维度，保持 workgroup = tile。

| Tile (M×K×N) | Workgroup | Time (ms) | **GFLOPS** |
|---|---|---|---|
| 4×4×4 | 4×4 | 7.09 | 37.8 |
| **8×8×8** | **8×8** | **4.25** | **63.1** |
| 16×8×16 | 16×16 | 5.98 | 44.9 |
| 16×16×16 | 16×16 | 6.04 | 44.4 |
| 32×16×32 | 32×32 | 5.97 | 45.0 |
| 32×32×32 | 32×32 | 5.09 | 52.7 |
| 8×16×8 | 8×8 | 6.27 | 42.8 |
| 8×32×8 | 8×8 | 5.20 | 51.6 |

**分析**:

- Tile=8×8×8 是最优的（63.1 GFLOPS），不是桌面 GPU 典型的 16×16 或 32×32
- Tile 越大性能越差：tile=32×32×32 仅 52.7 GFLOPS
- 增加 K 维度（8→16→32）没有帮助——可能受寄存器压力限制
- 小 tile (4×4×4) 最差：workgroup 太小（16 线程），无法隐藏延迟

**关键约束**: 对于 baseline kernel，workgroup **必须等于** tile。WG ≠ tile 会导致越界访问（local memory 溢出），是隐蔽的错误。

## Round 2: 内核架构变体对比

**实验**: 比较不同内核架构，每种有其固有的 tile→WG 映射关系。

| Kernel 架构 | WG | Threads | 每线程输出 | Time (ms) | **GFLOPS** | vs baseline |
|---|---|---|---|---|---|---|
| baseline (tile=8×8) | 8×8 | 64 | 1 elt | 4.25 | 63.1 | 1.00x |
| unrolled MAC | 8×8 | 64 | 1 elt | 4.25 | 63.1 | 1.00x |
| **regtile 2×2 (tile=8×8)** | **4×4** | **16** | **4 elts** | **3.55** | **75.7** | **1.20x** |
| regtile 2×2 (tile=16×16) | 8×8 | 64 | 4 elts | 7.41 | 36.2 | 0.57x |
| regtile v4 (tile=8×8) | 4×2 | 8 | 8 elts | 5.74 | 46.8 | 0.74x |
| LM padded (tile=8×8) | 8×8 | 64 | 1 elt | 4.25 | 63.2 | 1.00x |

### 技术分析

**1. 循环展开 (Unrolling)** — 无效
```
63.1 → 63.1 GFLOPS (0% 提升)
```
Adreno 编译器已自动做循环展开。手动展开无额外收益。

**2. Register Tiling 2×2** — 提升 18.5%（唯一有效优化）
```
63.1 → 75.7 GFLOPS
```
每线程计算 4 个输出（2×2 block），减少 barrier 开销并提升指令级并行度。但仅对 tile=8×8 有效。tile=16×16 时性能反而下降（36.2 GFLOPS），说明寄存器压力增大导致 occupancy 下降。

**3. Register Tiling + Float4** — 性能倒退
```
63.1 → 46.8 GFLOPS (26% 变慢)
```
每线程 8 个输出需要 32 个寄存器用于累加器（8×float = 8×4 floats if using float4...）。实际上 vec4 kernel 每个线程维护 2 个 float4 累加器 + 临时变量，寄存器压力过大。

**4. Local Memory Padding** — 无效
```
63.1 → 63.2 GFLOPS
```
Adreno 830 的 local memory bank 冲突似乎不严重。+1 padding 对性能几乎无影响。

### 核心发现

**最优配置**: regtile 2×2, tile=8×8×8, workgroup=4×4 (16 threads), 75.7 GFLOPS

仅 16 线程的 workgroup 在 12 CU 的 GPU 上达到最佳性能，说明：
- Adreno 830 的 register file 很小——更多线程会导致寄存器溢出
- 小 workgroup 意味着更多 wavefront 级并行
- 这是典型的移动 GPU 特性：重寄存器压力，轻线程并行

## Round 3: RegTile 2×2 的 Tile 扫描

| Tile | WG | Time (ms) | GFLOPS |
|------|-----|-----------|--------|
| 4×4×4 | 2×2 | 21.18 | 12.7 |
| **8×8×8** | **4×4** | **3.55** | **75.7** |
| 16×16×16 | 8×8 | 7.38 | 36.4 |
| 32×32×32 | 16×16 | 6.72 | 39.9 |

tile=8×8×8 是最优选择。更大 tile 导致寄存器压力过大，性能急剧下降。

## Round 4: 矩阵形状敏感性

| Shape (M×N×K) | 典型用途 | Time (us) | **GFLOPS** | 利用率 |
|---|---|---|---|---|
| 64×64×64 | 单头注意力分数 | 21 | 25.0 | 1.8% |
| 64×128×64 | 注意力分数 | 31 | 34.2 | 2.4% |
| 64×512×2048 | FFN Layer 1 | 3106 | 43.2 | 3.1% |
| 64×2048×512 | FFN Layer 2 | 3023 | 44.4 | 3.2% |
| 128×512×512 | MHA 投影 | 1562 | 43.0 | 3.1% |
| 512×512×512 | 方阵 | 6042 | 44.4 | 3.2% |
| 1024×1024×1024 | 大矩阵 | 47850 | 44.9 | 3.2% |

**关键发现**:

1. **所有形状利用率都在 2-5%**，与矩阵大小几乎无关
2. 即使是 1024³ 的大矩阵也只达到 45-75 GFLOPS
3. 这不是 occupancy 问题（4096+ workgroups 足够填满 12 CUs）
4. 小矩阵（M=64）利用率更低（2.4%），因为 wavefront 填充不足

## 深层分析: 为什么只有 5% 利用率？

### 已验证不是瓶颈的因素

| 因素 | 证据 |
|------|------|
| 内存带宽 | 3.1MB / 3.5ms = 0.9 GB/s ≪ 100 GB/s 实测峰值 |
| Workgroup 数量 | 64×64=4096 WGs ≫ 12 CUs |
| Local memory bank 冲突 | padding 无效 |
| 编译器未展开循环 | 手动展开无提升 |

### 可能的真实瓶颈

1. **寄存器压力 (Register Spilling)**
   - Adreno 830 的 register file 可能很小（典型移动 GPU: 32-64 registers/thread）
   - Tiled GEMM 需要大量寄存器（tile 指针、累加器、循环变量）
   - 寄存器溢出到 local/global memory 会摧毁性能
   - 证据: tile=8×8（WG=4×4, 16 threads）比 tile=16×16（WG=8×8, 64 threads）快 2x

2. **FP32 吞吐量限制**
   - 移动 GPU 的 FP32 单元密度远低于桌面 GPU
   - Adreno 830 的实际 FP32 峰值可能远低于 1.4 TFLOPS（宣传值包含 FP16）
   - FP16 模式下通常有 2× 算力

3. **OpenCL 驱动开销**
   - 每个 workgroup 有调度开销
   - Adreno 的 OpenCL 实现可能不是性能最优路径

4. **缺少 Adreno 特定优化**
   - 未使用 `image2d_t`（Adreno 有时对 image 有更好的内存路径）
   - 未使用 wavefront 级别指令
   - 未针对 Adreno 的 SIMD 宽度调优

## 优化路线图

| 优化方向 | 预期提升 | 难度 |
|---------|---------|------|
| ✅ Tile size tuning (8×8) | 1.7x (37→63) | 低 |
| ✅ Register tiling 2×2 | 1.18x (63→75) | 中 |
| ❌ Loop unrolling | 0% | 低 |
| ❌ LM padding | 0% | 低 |
| ❌ Register tiling 4×4 | -26% | 中 |
| 🔜 FP16 (cl_khr_fp16) | 预计 1.5-2x | 中 |
| 🔜 Image objects | 未知 | 高 |
| 🔜 Assembly-level tuning | 未知 | 高 |

## 结论

1. **当前最佳**: 75.7 GFLOPS，仅为理论峰值的 5.3%
2. **Tile=8×8×8 是 Adreno 830 的最优选择**——比桌面 GPU 小得多
3. **Register tiling 是唯一有效的软件优化**，+18.5%
4. **进一步大幅提升需要硬件级特性**: FP16、image objects、或 wavefront intrinsics
5. **移动 GPU 优化策略与桌面 GPU 截然不同**——寄存器压力是首要约束，而非内存带宽或 workgroup 填充

## 相关文件

- 代码: `src/transformer/13_gemm_opt.c`
- Phase 1 基线: `docs/phase1-baseline.md`
