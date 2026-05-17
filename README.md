# OpenCL Transformer 推理 —— 在手机上跑 Transformer

> 从零手写 OpenCL Kernel，在骁龙手机上跑 Transformer 模型推理

一个以学习为目的的项目，用**手写的 OpenCL 内核**在 Qualcomm Adreno 移动 GPU 上
实现完整的 Transformer（encoder-decoder）推理引擎。每个 kernel、每一层、每一次
优化都按步骤实现，并配有性能分析和文档。

**模型**: 12 encoder / 6 decoder Transformer，d_model=512, nhead=8, d_ff=2048, vocab=32002（~8000 万参数）
**设备**: 骁龙 8 Gen 2（Adreno 740），6 个计算单元，OpenCL 3.0
**性能**: 单次前向推理 0.74 秒（seq=32），预计生成吞吐 ~51 tokens/s

---

## 快速开始

### 环境要求

| 依赖 | 说明 |
|------|------|
| Android NDK | r27+，用于交叉编译 |
| CMake | 3.10+ |
| ADB | 连接手机 |
| Android 设备 | 带 Qualcomm Adreno GPU，支持 OpenCL 3.0（骁龙 8 Gen 1/2/3 等） |
| Python 3 | 导出权重时需要（PyTorch + numpy） |

### 一分钟跑起来

```bash
# 1. 合并模型分片
bash phase2_transformer/scripts/join_model.sh
# 把 8 个 50MB 的分片合并成 phase2_transformer/weights/model.bin（~366MB）

# 2. 推送模型到手机
adb push phase2_transformer/weights/model.bin /data/local/tmp/learningCL/

# 3. 编译
mkdir -p build && cd build
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-21 \
    -DCMAKE_BUILD_TYPE=Release
cmake --build . --target t18_optimize

# 4. 推到手机运行
adb push t18_optimize /data/local/tmp/learningCL/
adb shell "chmod +x /data/local/tmp/learningCL/t18_optimize"
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize 32"
```

预期输出: `Total inference: ~740 ms`（不同设备有差异）

### 用自己的模型

```bash
# 导出 PyTorch checkpoint 为 flat weights
python3 phase2_transformer/scripts/export_weights.py /path/to/checkpoint.pt --out_dir phase2_transformer/weights/

# 推送模型
adb push phase2_transformer/weights/model.bin /data/local/tmp/learningCL/

# 跑
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize 32"
```

---

## 项目结构

```
infer/
├── include/                    # 共享：OpenCL 头文件 + 兼容层
│   ├── CL/                     #   Khronos OpenCL 头文件（内置，无需 SDK）
│   └── compat.h                #   跨平台 OpenCL 抽象
├── lib/                        # 共享：libOpenCL.so（从设备提取）
│
├── phase1_opencl/              # ===== 阶段一：OpenCL 基础 =====
│   ├── vec_add.c               #   入门：向量加法
│   ├── 01_local_memory.c       #   局部内存 tiling
│   ├── 02_pipeline.c           #   多 kernel 流水线
│   ├── 03_tuning.c             #   自动调优框架
│   ├── 04_int8_vs_fp16.c       #   INT8 / FP16 精度对比
│   └── docs/                   #   阶段一文档
│       ├── 00-overview.md      #     OpenCL 编程模型
│       ├── 01-local-memory.md  #     局部内存与 tiling
│       ├── 02-pipeline.md      #     多 kernel 流水线
│       ├── 03-tuning.md        #     自动调优方法论
│       └── 04-int8-vs-fp16.md  #     INT8 vs FP16 分析
│
├── phase2_transformer/         # ===== 阶段二：Transformer 推理 =====
│   ├── include/                #   Transformer 专属头文件
│   │   ├── transformer.h       #     模型配置 + 工具函数
│   │   └── transform_kernels.h #     共享 OpenCL kernel 源码
│   ├── 01_gemm.c               #   矩阵乘法（朴素→tiling→vec4）
│   ├── 02_elementwise.c        #   Bias、ReLU、GELU、残差
│   ├── 03_softmax.c            #   Softmax（三趟 vs 融合）
│   ├── 04_layernorm.c          #   LayerNorm（三趟 vs 融合）
│   ├── 05_linear.c             #   线性层 = GEMM + bias
│   ├── 06_attention.c          #   缩放点积注意力
│   ├── 07_mha.c                #   多头注意力（MHA）
│   ├── 08_ffn.c                #   前馈网络（FFN）
│   ├── 09_gemm_nt.c            #   GEMM NT（A × B^T）
│   ├── 10_transpose.c          #   矩阵转置
│   ├── 11_embedding.c          #   嵌入查找 + 位置编码
│   ├── 12_mask_ops.c           #   Causal mask、padding mask
│   ├── 13_gemm_opt.c           #   GEMM 优化深度探索
│   ├── 14_precision.c          #   FP32/FP16/INT8 对比
│   ├── 15_gemm_v2.c            #   llama.cpp 风格大 tile 实验
│   ├── 16_assembly.c           #   完整模型组装（baseline）
│   ├── 17_kv_cache.c           #   KV Cache 增量解码
│   ├── 18_optimize.c           #   Kernel 缓存优化（37.5x 加速）
│   ├── scripts/                #   工具脚本
│   │   ├── export_weights.py   #     PyTorch checkpoint → .bin
│   │   ├── verify_accuracy.py  #     OpenCL vs PyTorch 精度对比
│   │   ├── debug_layers.py     #     逐层 PyTorch 参考输出
│   │   ├── join_model.sh       #     合并模型分片
│   │   ├── run.sh              #     编译→推送→运行 工作流
│   │   └── pull.sh             #     从设备拉取数据
│   ├── weights/                #   模型权重（git 分片存储）
│   └── docs/                   #   阶段二文档
│       ├── device-comparison.md     #   骁龙 830 vs 740 对比
│       ├── phase1-baseline.md       #   基础模块性能摸底
│       ├── phase2-gemm-optimization.md  #   GEMM 优化深度分析
│       ├── phase3-precision.md      #   FP32/FP16/INT8 精度
│       ├── phase4-assembly-report.md    #   完整模型组装报告
│       └── phase4-optimization.md       #   Kernel 缓存优化
│
├── example/                    # 参考：llama.cpp OpenCL kernel
├── CMakeLists.txt              # 构建系统（18 个 target）
├── Makefile                    # 备选：macOS 构建
├── CLAUDE.md                   # Claude Code 项目说明
├── LICENSE                     # MIT
└── README.md                   # 本文件
```

---

## 学习路径

本项目按顺序阅读——每个文件都建立在前面文件的基础上：

### 阶段一：OpenCL 基础（phase1_opencl/）
学习 OpenCL 核心概念：局部内存 tiling、向量化加载（float4）、工作组大小调优、softmax/layernorm 的规约操作。

### 阶段二：Transformer 组件（phase2_transformer/ 01-15）
逐个实现 Transformer 的每个子模块：线性层、缩放点积注意力、多头注意力（PyTorch 交错 head 布局）、前馈网络、嵌入查找、位置编码、causal mask。

### 阶段三：完整模型组装（phase2_transformer/16_assembly.c）
把所有组件串起来：12 层 encoder + 6 层 decoder、cross-attention、从 PyTorch checkpoint 加载权重、精度验证。

### 阶段四：性能优化（phase2_transformer/18_optimize.c）
性能分析发现每次前向传播编译了约 1050 个 kernel（占总时间 88%）。一个简单的 11 条目 kernel 缓存带来 **37.5 倍加速**（27.8s → 0.74s）。

---

## 性能数据

| 基准测试 | Adreno 740 (6 CU) | Adreno 830 (12 CU) |
|---------|-------------------|---------------------|
| GEMM 峰值 (FP32) | 26.4 GFLOPS | 75.7 GFLOPS |
| GEMM 峰值 (FP16) | 92.5 GFLOPS | — |
| 完整模型 (seq=32, baseline) | 27.8s | — |
| 完整模型 (seq=32, 优化后) | **0.74s** | — |
| 预估生成吞吐 | ~51 tok/s | — |

详见 [device-comparison.md](phase2_transformer/docs/device-comparison.md) 和 [phase4-optimization.md](phase2_transformer/docs/phase4-optimization.md)。

---

## 关键技术经验

1. **Adreno GPU 是编译密集型，不是计算密集型。** 每次 `clBuildProgram` 花费 25-50ms。缓存 11 个 kernel 消除了 99% 的编译开销。

2. **小工作组在移动端更好。** llama.cpp 风格的 128 线程 kernel 在 Adreno 740（6 CU）上的性能只有简单 16 线程 kernel 的 0.16 倍。大工作组需要更多并行资源，而移动 GPU 没有。

3. **In-place GEMM 有竞态条件。** 把 GEMM 输出写到输入同一个 buffer 会导致跨工作组竞态。始终用独立的输出 buffer。

4. **INT8 dot_product8 在这个 GPU 上只快了 ~10%。** ALU 不是瓶颈——内存带宽和 kernel 启动开销才是。

5. **权重布局很关键。** PyTorch 的 Linear 权重是 (out_features, in_features)。我们的 GEMM C = A × B 需要 B 是 (in_features, out_features)。必须 transpose 并验证。

---

## 文档索引

| 文档 | 内容 |
|------|------|
| [00-overview](phase1_opencl/docs/00-overview.md) | OpenCL 编程模型、核心概念 |
| [01-local-memory](phase1_opencl/docs/01-local-memory.md) | 局部内存 tiling、工作组设计 |
| [02-pipeline](phase1_opencl/docs/02-pipeline.md) | 多 kernel 流水线、事件依赖 |
| [03-tuning](phase1_opencl/docs/03-tuning.md) | 自动调优框架、tile 大小扫描 |
| [04-int8-vs-fp16](phase1_opencl/docs/04-int8-vs-fp16.md) | Adreno GPU 上的混合精度 |
| [device-comparison](phase2_transformer/docs/device-comparison.md) | Adreno 830 vs 740 性能对比 |
| [phase1-baseline](phase2_transformer/docs/phase1-baseline.md) | 核心算子性能摸底（GEMM、softmax、layernorm） |
| [phase2-gemm-optimization](phase2_transformer/docs/phase2-gemm-optimization.md) | GEMM 优化深度分析（tile 扫描、regTile、LM padding） |
| [phase3-precision](phase2_transformer/docs/phase3-precision.md) | FP32/FP16/INT8 精度与性能 |
| [phase4-assembly-report](phase2_transformer/docs/phase4-assembly-report.md) | 完整模型组装、5 个 bug 修复、精度验证 |
| [phase4-optimization](phase2_transformer/docs/phase4-optimization.md) | 热点分析、kernel 缓存、37.5x 加速 |

---

## FAQ

**Q: 需要安装 OpenCL SDK 吗？**
不需要。OpenCL 头文件（`include/CL/`）和设备的 `libOpenCL.so`（`lib/`）都在项目里。只需要 Android NDK 做交叉编译。

**Q: 能在桌面 GPU 上跑吗？**
Kernel 是标准 OpenCL 3.0，理论上支持任何 OpenCL GPU。macOS 可以用 `Makefile` 构建（对接系统 OpenCL framework）。Linux/Windows 只需微调 `CMakeLists.txt`。

**Q: 怎么用自己的训练模型？**
用 `phase2_transformer/scripts/export_weights.py` 导出 PyTorch checkpoint。脚本会自动处理权重转置。你的模型必须使用 `batch_first=True, norm_first=True`（PyTorch nn.Transformer 默认值）。

**Q: 为什么我的设备比文档里的数据慢？**
性能因 GPU 差异很大。Adreno 830（12 CU，小米 15）的 GEMM 大约是 Adreno 740（6 CU，骁龙 8 Gen 2）的 3 倍。详见 `phase2_transformer/docs/device-comparison.md`。

**Q: 支持 beam search 吗？**
暂不支持。当前实现做 teacher-forcing 和贪心单 token 生成。KV Cache 的基础设施在 `17_kv_cache.c` 中部分实现（受限于 Adreno 驱动的 buffer 数量限制）。

**Q: 能输入中文直接出英文翻译吗？**
推理引擎是正确的（已验证和 PyTorch 一致），但还缺 tokenizer（中文文本 ↔ token IDs）和自回归生成循环。这两个加上就可以端到端翻译了。

---

## License

MIT — 见 [LICENSE](LICENSE) 文件。
