# OpenCL 编程范式

## 三层模型

```
应用层:  vec_add.c (C 代码，跑在 host CPU)
  │
  ├─► OpenCL Runtime (libOpenCL.so)
  │     clGetPlatformIDs → clGetDeviceIDs → clCreateContext
  │     clCreateBuffer → clEnqueueWriteBuffer → clEnqueueNDRange
  │
  └─► Kernel (OpenCL C，跑在 device GPU)
        __kernel void vec_add(__global const float *a, ...)
```

主机负责控制流，设备负责数据并行计算。两者通过 command queue 通信。

## 核心对象层次

```
Platform  →  Device  →  Context  →  CommandQueue
                │
                ├─► Program  →  Kernel  →  EnqueueNDRange
                │
                └─► Buffer (CL_MEM_READ_ONLY / WRITE_ONLY / READ_WRITE)
```

- **Platform**: 一个厂商一个（如 QUALCOMM）
- **Device**: GPU、CPU、Accelerator
- **Context**: 设备 + 内存的"房间"，buffer 和 program 绑定到 context
- **CommandQueue**: "传送带"，所有操作异步提交
- **Program**: kernel 源码编译后的产物
- **Kernel**: program 里一个具体的 `__kernel` 函数实例

## 并行模型: NDRange

```
Global size = 1024,  Local size = 64

│←─────────── global_range = 1024 ──────────→│
┌──────┬──────┬──────┬──────┬──────┬──────┬──┐
│ wg 0 │ wg 1 │ wg 2 │ ...  │      │      │wg│   16 个 work-group
│64个  │64个  │64个  │      │      │      │64│
└──────┴──────┴──────┴──────┴──────┴──────┴──┘

一个 work-item 就是一个线程，通过 get_global_id(0) 知道自己在哪。
一个 work-group 内的线程可以共享 local memory 和 barrier 同步。
不同 work-group 之间无法同步。
```

## 标准生命周期（8 步）

| 步骤 | API | 说明 |
|------|-----|------|
| 1 | `clGetPlatformIDs` | 找平台 |
| 2 | `clGetDeviceIDs` | 找 GPU |
| 3 | `clCreateContext` | 创建上下文 |
| 4 | `clCreateCommandQueue` | 创建命令队列（开启 profiling） |
| 5 | `clCreateBuffer` + `clEnqueueWriteBuffer` | 分配设备内存 + 拷入数据 |
| 6 | `clCreateProgramWithSource` + `clBuildProgram` + `clCreateKernel` | 编译 kernel |
| 7 | `clSetKernelArg` + `clEnqueueNDRangeKernel` | 设参数 + 执行 |
| 8 | `clEnqueueReadBuffer` + `clRelease*` | 取回结果 + 释放资源 |

## 我的设备

| 项目 | 参数 |
|------|------|
| 手机 | 小米 15 (24129PN74C) |
| SoC | SM8750 Snapdragon 8 Elite |
| GPU | Qualcomm Adreno 830 |
| OpenCL | 3.0 FULL_PROFILE |
| Compute Units | 12 |
| Max WorkGroup | 1024 |
| 全局内存 | ~5.4 GB (共享) |
| FP16 | 支持 (cl_khr_fp16) |

## 开发流程

```
编辑 src/*.c → bash scripts/run.sh → 手机上跑 → 拉回 data/ 分析
```

所有依赖（头文件、库）都在项目内，不需要系统安装 OpenCL SDK。
