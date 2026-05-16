# Phase 1: Transformer 推理基础模块 — 性能摸底

> 目标：在 Qualcomm Adreno 830 (OpenCL 3.0) 上实现 "Attention Is All You Need" Transformer 模型的端到端推理。本阶段完成全部底层算子的实现与性能摸底。

## 模块全景

共实现 **12 个独立模块**，每个模块包含多个 kernel 变体（naive → 优化 → 融合）、CPU 参考验证、性能测量（GFLOPS / BW）和 auto-tuning。

### Phase 1: 核心原语 (src/transformer/01-04)

| # | 文件 | 内容 | Kernel 变体 |
|---|------|------|------------|
| 01 | `01_gemm.c` | GEMM: C = A × B | naive → tiled (local mem) → **tiled+vec4** + auto-tune tile size |
| 02 | `02_elementwise.c` | bias_add, ReLU, GELU, residual_add | scalar → float4, workgroup sweep |
| 03 | `03_softmax.c` | Row-wise softmax | 3-pass (3 kernels) → **fused** (1 kernel, local reduction) |
| 04 | `04_layernorm.c` | Layer Normalization | 3-pass → **fused** (two-stage reduction) |

### Phase 2: 层组件 (src/transformer/05-08)

| # | 文件 | 内容 | 关键展示 |
|---|------|------|---------|
| 05 | `05_linear.c` | Linear = GEMM + bias | shape sweep（MHA/FFN 典型形状），GEMM vs bias 占比 |
| 06 | `06_attention.c` | Scaled Dot-Product Attention | Q×K^T → scale → softmax → ×V，causal mask，seq_len scaling |
| 07 | `07_mha.c` | Multi-Head Attention | QKV 分离投影 vs **融合投影** (1 GEMM 替代 3 GEMM) |
| 08 | `08_ffn.c` | Feed-Forward Network | GEMM→bias→ReLU (分离) vs **GEMM+ReLU (融合)** |

### Phase 2b: 补充算子 (src/transformer/09-12)

| # | 文件 | 内容 | 关键展示 |
|---|------|------|---------|
| 09 | `09_gemm_nt.c` | GEMM NT: C = A × B^T | 注意力 Q×K^T 专用，naive → tiled → vec4 |
| 10 | `10_transpose.c` | 矩阵转置 | naive → tiled (local memory)，shape scaling |
| 11 | `11_embedding.c` | Embedding 查表 + Positional Encoding | 分离 vs **融合** (embed+PE 单 kernel) |
| 12 | `12_mask_ops.c` | Causal mask, Scalar mul/bias, Masked fill | 内存密集型操作性能对比 |

## 关键架构决策

### 共享内核头文件

`include/transform_kernels.h` 提供所有模块共用的最优内核：

- `KERNEL_GEMM_TILED` — 分块 GEMM，tile 大小编译期可配
- `KERNEL_SOFTMAX_FUSED` — 融合 softmax，支持 cols ≤ 1024
- `KERNEL_LAYERNORM_FUSED` — 融合 LayerNorm，支持 cols ≤ 1024
- `KERNEL_BIAS_ADD`, `KERNEL_RELU`, `KERNEL_RESIDUAL_ADD` — 基础元素操作

### 配置头文件

`include/transformer.h` 定义模型配置（d_model=512, d_ff=2048, h=8, N=6）和通用工具函数。

### 编译系统

- **CMakeLists.txt**: Android NDK 交叉编译 arm64-v8a，API 21
- **Makefile**: macOS 本地编译 (Apple OpenCL framework)，用于快速验证
- **scripts/run.sh**: Android 设备一键构建→推送→运行→拉取

## Adreno 830 性能基线

### 计算密集型

| 操作 | Shape | Time | **GFLOPS** | 备注 |
|------|-------|------|-----------|------|
| GEMM NN tiled_v4 | 512³ | 4.8ms | 56 | 最优 tile=8×8, wg=8×8 |
| GEMM NN tiled_v4 | 1024³ | 38.2ms | 56 | 大矩阵不提升 |
| GEMM NN (via Linear) | 64×2048×512 | 3.0ms | 44 | seq_len × d_ff |
| GEMM NT tiled | 64×64×64 | 15us | 35 | 注意力分数计算 |
| Linear (end-to-end) | 64×512→2048 | 3.0ms | 44 | GEMM 占 >99% |
| Attention (full) | 64×64 d_k=64 | 51us | 21 | QK^T=21, SM=7, AttnV=23us |
| FFN (end-to-end) | 64×512→2048→512 | 6.2ms | 43 | Layer1 50%, Layer2 50% |

**核心发现**: Adreno 830 理论算力 ~1.4 TFLOPS (FP32)，但当前 GEMM 仅达到 **~55 GFLOPS，利用率 < 5%**。主要瓶颈：
- Tile size 需针对 Adreno 架构调整（最优 tile=8×8，非典型的 16×16）
- 尚未使用 FP16 (`cl_khr_fp16` 可用)
- 未使用 image object 等 Adreno 特化特性

### 内存密集型

| 操作 | Data size | Time | **BW** | 备注 |
|------|-----------|------|--------|------|
| bias_add | 128KB | 5.4us | 73 GB/s | float4 无加速（已带宽饱和） |
| ReLU | 128KB | 4.2us | 63 GB/s | |
| GELU | 128KB | 4.2us | 62 GB/s | |
| residual_add | 128KB | 4.2us | 94 GB/s | 3 次内存操作 |
| Transpose (tiled) | 128KB | 10us | 27 GB/s | 随机访问模式 |

**关键发现**: 
- float4 向量化对内存密集型操作无加速——标量版本已饱和带宽
- 最优 workgroup size: 32-128（非最大的 1024）
- 峰值实测带宽约 **100 GB/s**

### 规约/归一化

| 操作 | Shape | 3-pass | **Fused** | Speedup |
|------|-------|--------|----------|---------|
| Softmax | 64×64 | 59us | 6.9us | **8.5x** |
| Softmax | 64×256 | 226us | 10us | **22.6x** |
| Softmax | 4×512 | 477us | 5.9us | **81x** |
| LayerNorm | 64×256 | 185us | 7.9us | **22.9x** |
| LayerNorm | 64×512 | 362us | 11us | **32.9x** |
| LayerNorm | 64×1024 | 571us | 15us | **37.8x** |

**关键发现**: Fused kernel 通过单次 local memory reduction 替代多次 global memory 往返，加速比随 cols 增大而提升。每个 workgroup 处理一行，每线程累加 `cols/lsz` 个元素。

### MHA / FFN 层级别

| 操作 | Shape | Time | 备注 |
|------|-------|------|------|
| MHA QKV (separate) | 32×256×4heads | 353us | 3×GEMM + 3×bias |
| MHA QKV (**fused**) | 32×256×4heads | 296us | 1×GEMM + 1×bias, **1.2x** speedup |
| FFN L1 (separate) | 64×512→2048 | ~3.1ms | GEMM + bias + ReLU (3 kernels) |
| FFN L1 (**fused**) | 64×512→2048 | ~3.1ms | GEMM+ReLU (1 kernel), **1.0x** — 瓶颈在 GEMM |

## Bug 记录与分析

本阶段发现并修复了 **5 个 bug**，均具有典型学习价值：

### Bug 1: 未设 kernel args 就 launch → segfault (严重)

**位置**: `02_elementwise.c:run_element_kernel()`

**根因**: 函数内部创建了新的 `cl_kernel` 对象但未调用 `clSetKernelArg`，调用者设置的 args 在另一个 kernel 对象上。macOS 上侥幸未 crash，Adreno 上 GPU 访问野指针直接 segfault。

**修复**: 重构为 `time_kernel(cl_ctx*, cl_kernel, ...)`，接收调用者已配置好参数的 kernel，不再内部创建。

**教训**: kernel 对象和 kernel 参数是绑定的；每个 `clCreateKernel` 返回新对象需要独立设置参数。

### Bug 2: Fused reduction 的 local memory 溢出 (功能错误)

**位置**: `04_layernorm.c`, `03_softmax.c` 内联内核

**根因**: 内核声明 `__local float scratch[256]`，但仅加载 `scratch[lid]`（单个元素），当 `cols > lsz` 时超出 256 的元素被丢弃，导致 mean/variance 计算错误。

**修复**: 改用 `for (c = lid; c < cols; c += lsz)` 模式，每线程循环累加多个元素后再做 tree reduction。

**教训**: local memory reduction 必须处理 `cols > workgroup_size` 的情况。

### Bug 3: In-place kernel 的 warmup 导致数据累积污染 (数据错误)

**位置**: `05_linear.c`, `08_ffn.c`, `07_mha.c` 中的 `run_bias_add`, `run_relu`

**根因**: `bias_add(d_H, d_b1, d_H)` 从 d_H 读、写回 d_H。warmup 迭代（10次）每次都执行 `d_H += bias`，最终 d_H 包含 `GEMM_result + 11*bias` 而非 `GEMM_result + 1*bias`。

GEMM 不受影响因为 `C = A×B` 不读取 C。

**修复**: 对 in-place 操作用 0 次 warmup。

**教训**: warmup 只对幂等操作（纯写入）安全；对读写操作需要在 warmup 和 timed run 之间恢复输入数据，或使用独立 buffer。

### Bug 4: MHA 融合 QKV 缺少 bias (功能错误)

**位置**: `07_mha.c`

**根因**: 分离版本: `Q = X×W_Q + b_Q`。融合版本: `[Q|K|V] = X×[W_Q|W_K|W_V]` — 忘记了 bias。误差 `max_err=14.76` 全因缺失 bias。

**修复**: 创建融合 bias `[b_Q|b_K|b_V]`，融合 GEMM 后执行一次 bias_add。

**教训**: 融合多个操作时，所有原始操作的效果都必须保留。

### Bug 5: 测试参考数据不一致 (验证错误)

**位置**: `12_mask_ops.c`

**根因**: `causal_mask` 先修改 `d_mat`（部分元素→-INF），然后 `scalar_mul` 读取修改后的 `d_mat` 乘以 scalar。但 CPU 参考用原始 `mat_in`（无 -INF）做乘法。GPU 和 CPU 的输入数据不同。

**修复**: 在 scalar_mul 测试前重新上传原始数据到 `d_mat`。

**教训**: 在 GPU 上做 in-place 修改后，后续测试的 CPU 参考需要用相同的修改后数据，或重新上传原始数据。

## 工程项目结构

```
infer/
├── include/
│   ├── compat.h              # macOS/Android OpenCL 兼容层
│   ├── transformer.h          # 模型配置 + 工具函数
│   ├── transform_kernels.h    # 共享 OpenCL 内核 (GEMM, Softmax, LayerNorm, etc.)
│   └── CL/                    # Khronos OpenCL 头文件
├── lib/
│   └── libOpenCL.so           # 从设备提取的 OpenCL 库
├── src/
│   ├── vec_add.c              # 入门: 向量加法
│   ├── 01_local_memory.c      # 入门: local memory tiling
│   ├── 02_pipeline.c          # 入门: 多 kernel 流水线
│   ├── 03_tuning.c            # 入门: auto-tuning
│   ├── 04_int8_vs_fp16.c      # 入门: 精度对比
│   └── transformer/           # ★ 本阶段: 12 个 Transformer 模块
│       ├── 01_gemm.c          # GEMM NN
│       ├── 02_elementwise.c   # 元素操作
│       ├── 03_softmax.c       # Softmax
│       ├── 04_layernorm.c     # LayerNorm
│       ├── 05_linear.c        # Linear 层
│       ├── 06_attention.c     # Attention
│       ├── 07_mha.c           # Multi-Head Attention
│       ├── 08_ffn.c           # Feed-Forward Network
│       ├── 09_gemm_nt.c       # GEMM NT (Q×K^T)
│       ├── 10_transpose.c     # 转置
│       ├── 11_embedding.c     # Embedding + PE
│       └── 12_mask_ops.c      # Mask / Scalar 操作
├── CMakeLists.txt             # Android NDK 构建
├── Makefile                   # macOS 本地构建
└── scripts/
    ├── run.sh                 # 构建→推送→运行→拉取
    └── pull.sh                # 从设备拉取数据
```

## 下一步

### Phase 3: 模型组装
- Transformer Block (MHA + Add&Norm + FFN + Add&Norm)
- 完整 Encoder/Decoder 堆叠
- 端到端推理 pipeline

### Phase 4: 性能优化
- **GEMM 深度优化**: 针对 Adreno 830 架构调优（wavefront 大小、寄存器压力、prefetch）
- **FP16**: 启用 `cl_khr_fp16`，预计 2x 算力提升
- **Kernel Fusion**: Fused MHA、Fused residual+LayerNorm
- **权重加载**: 从文件加载训练好的 PyTorch 模型权重
- **Memory planning**: 预分配、buffer 复用、减少 host↔device 传输
