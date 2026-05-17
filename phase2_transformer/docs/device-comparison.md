# Device Comparison: Adreno 830 vs Adreno 740

> 两台设备的性能基线对比

## 硬件规格

| 规格 | Adreno 830 | Adreno 740 |
|------|-----------|-----------|
| **芯片** | Snapdragon 8 Elite | Snapdragon 8 Gen 2 |
| **手机** | Xiaomi 15 | Motorola XT2301-5 |
| **GPU** | Adreno 830 | Adreno 740 |
| **OpenCL** | 3.0 | 3.0 |
| **Compute Units** | 12 | 6 |
| **Max Workgroup** | 1024 | 1024 |
| **Global Memory** | ~5.4 GB | 5.5 GB |
| **FP16** | cl_khr_fp16 | cl_khr_fp16 |
| **INT8 dot product** | cl_qcom_dot_product8 | cl_qcom_dot_product8 |
| **ADB serial** | 8d1292c6 | ZY22GCD284 |

## GEMM 性能

| 指标 | Adreno 830 | Adreno 740 | 比值 |
|------|-----------|-----------|------|
| Baseline tile=8×8 | 63.1 GFLOPS | 14.7 GFLOPS | 4.3× |
| **Best (regtile 2×2)** | **75.7 GFLOPS** | **26.4 GFLOPS** | 2.9× |
| 最优 Tile (baseline) | 8×8×8 | 4×4×4 | — |
| 最优 Tile (regtile) | 8×8×8 | 8×8×8 | — |
| RegTile speedup | 1.18× | **1.80×** | — |
| Vec4 speedup | 0.74× (倒退) | **1.54×** | — |
| 利用率 vs 理论峰值 | 5.3% | 1.9% | — |
| FP32 → FP16 加速 | 1.21× | **1.37×** | — |

### 架构差异分析

1. **RegTile 2×2 在 740 上效果显著** (1.80× vs 1.18×):
   - 740 的寄存器文件更小，减少寄存器压力收益更大
   - Tile=4×4×4 在 baseline 上最优也证实了这一点

2. **Vec4 在 740 上有收益** (1.54× vs 0.74×):
   - 830 上 vec4 因寄存器溢出而变慢
   - 740 上 vec4 的向量化加载抵消了额外开销

3. **FP16 加速更大** (1.37× vs 1.21×):
   - 740 的 FP32 单元相对更少
   - FP16 单元比例更高，切换收益更大

4. **每 CU 的 GFLOPS 相近**:
   - 830: 75.7 / 12 = 6.3 GFLOPS/CU
   - 740: 26.4 / 6 = 4.4 GFLOPS/CU
   - 830 每 CU 约 1.4× 更强（可能是架构代际提升）

## 内存带宽

| 操作 | Adreno 830 | Adreno 740 | 比值 |
|------|-----------|-----------|------|
| bias_add scalar | 73 GB/s | 33 GB/s | 2.2× |
| bias_add float4 | 67 GB/s | 55 GB/s | 1.2× |
| ReLU | 63 GB/s | 36 GB/s | 1.8× |
| GELU | 62 GB/s | 33 GB/s | 1.9× |
| residual_add | 94 GB/s | 51 GB/s | 1.8× |

- 830 的内存带宽约为 740 的 **1.8-2.2×**
- float4 在 740 上加速明显 (33→55 GB/s)，830 上几乎无加速

## 算子延迟

| 操作 | Shape | Adreno 830 | Adreno 740 | 比值 |
|------|-------|-----------|-----------|------|
| Softmax fused | 64×64 | 6.9 us | 9.0 us | 1.3× |
| Softmax 3-pass | 64×64 | 59 us | 90 us | 1.5× |
| LayerNorm fused | 64×512 | 11.0 us | 18.9 us | 1.7× |
| LayerNorm 3-pass | 64×512 | 362 us | 737 us | 2.0× |

- Fused kernel 的优势在 740 上更为明显（10× vs 39× speedup）
- 延迟比值随操作复杂度增加而变大

## 层级别性能

| Layer | Shape | Adreno 830 | Adreno 740 | 比值 |
|-------|-------|-----------|-----------|------|
| Linear (up-proj) | 64×512→2048 | 3.0 ms | 12.5 ms | 4.1× |
| Attention | 64×64, d_k=64 | 51 us | 118 us | 2.3× |
| MHA QKV fused | 32×256×4heads | 296 us | — | — |
| FFN | 64×512→2048→512 | 6.2 ms | 25.2 ms | 4.1× |

- 层级别延迟比值 (3-4×) 与 GEMM 比值 (2.9×) 基本一致
- Attention 比值更低 (2.3×) — softmax 等非 GEMM 操作占比更大

## 精度对比

| 精度 | Adreno 830 GOPS | Adreno 740 GOPS | vs FP32 (740) |
|------|----------------|----------------|--------------|
| FP32 | 75.9 | 26.4 | 1.00× |
| FP16 + FP32 acc | 91.8 (1.21×) | 36.2 (**1.37×**) | 1.37× |
| FP16 pure | 92.5 | 36.8 | **1.39×** |
| INT8 | 77.7 | 33.8 | 1.28× |

- FP16 在 740 上收益更大（1.37× vs 1.21×）
- INT8 在两台设备上都无硬件加速（均需 `cl_qcom_dot_product8`）

## 结论

1. **Adreno 830 约为 740 的 3-4× 算力**（GEMM 2.9×，内存 2×，总体 ~3.5×）
2. **740 对优化更敏感**: RegTile 1.80×、Vec4 1.54×、FP16 1.37×（830 上分别是 1.18×、0.74×、1.21×）
3. **740 的最优配置**: RegTile 2×2, tile=8×8×8, FP16 + FP32 acc
4. **830 的最优配置**: RegTile 2×2, tile=8×8×8, FP16 + FP32 acc（相同）
5. **两台设备都支持相同的扩展** (cl_khr_fp16, cl_qcom_dot_product8)，代码可复用
6. **后续开发以 Adreno 740 为基准**，优化在两台设备上均有效
