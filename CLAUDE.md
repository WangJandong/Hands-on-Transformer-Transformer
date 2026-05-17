# CLAUDE.md

这个文件为 Claude Code（claude.ai/code）提供项目指引。

## 概述

OpenCL GPU 计算项目：在 Qualcomm Adreno 移动 GPU 上手写 Transformer 推理。
工作流程：本地写 kernel 代码 → NDK 交叉编译到 ARM64 Android → ADB 推送到设备 →
运行 → 拉取结果数据回 host 分析。

主要目标设备：Motorola XT2301-5（骁龙 8 Gen 2 / Adreno 740 / 6 CU）。

详见 [README.md](README.md)。

## 构建与运行

```bash
# 完整流程：编译 → 推送 → 运行 → 拉取结果
bash phase2_transformer/scripts/run.sh [N]

# 手动编译
mkdir -p build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
         -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-21 \
         -DCMAKE_BUILD_TYPE=Release
cmake --build . --target t18_optimize

# 推送到设备
adb push build/t18_optimize /data/local/tmp/learningCL/
adb shell "chmod +x /data/local/tmp/learningCL/t18_optimize"

# 运行
adb shell "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/learningCL/t18_optimize [N]"

# 拉取数据
bash phase2_transformer/scripts/pull.sh [/data/local/tmp/learningCL/result.csv] [local.csv]
```

## 项目结构

```
phase1_opencl/          # 阶段一：OpenCL 基础（5 个程序 + 5 篇文档）
phase2_transformer/     # 阶段二：Transformer 推理（18 个程序 + 脚本 + 权重 + 文档）
  include/              #   Transformer 专属头文件
  scripts/              #   Python 工具 + shell 脚本
  weights/              #   模型权重（git 分片）
  docs/                 #   阶段二文档
include/                # 共享：OpenCL 头文件 + compat.h
lib/                    # 共享：libOpenCL.so
```

- **自包含**：`include/CL/`（Khronos 头文件）和 `lib/libOpenCL.so`（从设备提取）在项目内。不需要系统 OpenCL SDK。
- **CMakeLists.txt** 面向 OpenCL 3.0（`CL_TARGET_OPENCL_VERSION=300`）。
- **需要 NDK**：使用 API 21（arm64-v8a）。
- **Kernel 源码**以 C 字符串形式嵌入在每个 .c 文件中，不从 .cl 文件加载。
- **输出格式**：stdout 包含 `--- JSON ---` 标记行用于机器解析。

## 添加新程序

1. 复制 `phase1_opencl/` 或 `phase2_transformer/` 中已有的文件
2. 在 `CMakeLists.txt` 中添加 `add_executable(name path/to/file.c)` 和 `target_link_libraries(name OpenCL)`

## 设备参考

### 当前主力设备

| 项目 | 详情 |
|------|------|
| 型号 | Motorola XT2301-5 |
| 芯片 | 骁龙 8 Gen 2 |
| GPU | Qualcomm Adreno 740 |
| OpenCL | 3.0 Adreno(TM) 740 |
| 计算单元 | 6 |
| 最大工作组 | 1024 |
| 全局内存 | 5.5 GB |
| FP16 | `cl_khr_fp16` 支持 |
| INT8 dot | `cl_qcom_dot_product8` 支持 |
| ADB 序列号 | `ZY22GCD284` |

### 备用设备（上一台）

| 项目 | 详情 |
|------|------|
| 型号 | 小米 15 (24129PN74C) |
| GPU | Qualcomm Adreno 830 |
| 计算单元 | 12 |
| 全局内存 | ~5.4 GB |
| ADB 序列号 | `8d1292c6` |

### 性能对比

详见 `phase2_transformer/docs/device-comparison.md`。
快速参考（GEMM 最佳，FP32）：

| GPU | GFLOPS | CU | GFLOPS/CU |
|-----|--------|-----|-----------|
| Adreno 830 | 75.7 | 12 | 6.3 |
| Adreno 740 | 26.4 | 6 | 4.4 |
