# 局部内存（Local Memory）

## 内存层次

```
work-item 私有内存  — 寄存器级，最快（~0 延迟）
    │
local memory        — work-group 内共享，on-chip SRAM（~1 TB/s）
    │
global memory       — 所有 work-item 可访问，off-chip（~150 GB/s）
    │                  ← 这是 vec_add 默认用的
constant memory     — 只读，有专用 cache
```

local memory 的核心价值：把 global memory 的重复读取变成 local memory 的共享读取。

## 矩阵乘法的例子

### 朴素版：只用 global memory

```
每个 work-item 从 global memory 读 A 的一整行 + B 的一整列。
1024×1024 矩阵：每个元素被重复读 1024 次！
总数据搬运：2 × N³ × 4 bytes = 8 GB
```

### 分块版：local memory 协作

```
把 A 和 B 切成 16×16 的小块。

每个 work-group 的 256 个 work-item 协作：
  1. 把当前 tile 的 A 和 B 从 global 拷到 local (每人拷自己对应的元素)
  2. barrier() — 等所有人拷完
  3. 从 local memory 读数据计算 (极快)
  4. barrier() — 等所有人算完再 load 下一块
  5. 重复直到所有 tile 处理完

每个 global 元素只被读一次。
```

## 关键 API

```c
// 声明 local memory（kernel 内部）
__local float tileA[16][16];
__local float tileB[16][16];

// 同步 work-group 内所有 work-item
barrier(CLK_LOCAL_MEM_FENCE);  // 确保 local memory 写入对所有 work-item 可见
```

barrier 必须被 work-group 内**所有** work-item 执行到，否则死锁。所以不能放在 if/else 分支里。

## Adreno 830 实测结果

```
Matrix multiply 1024x1024 (tile=16)

matmul_naive    45.1 ms    47.6 GFLOPS
matmul_tiled    47.8 ms    44.9 GFLOPS   ← 反而慢了 6%!
```

### 为什么分块反而慢？

1. **矩阵不够大**：1024×1024 的数据量（4MB）在 Adreno 830 的 L2 cache 里能大量命中，global memory 的重复读被 cache 吸收了
2. **barrier 开销**：每个 tile 循环 2 次 barrier，总共 `2 × 64 = 128` 次 barrier，每次都是同步开销
3. **work-group 不够多**：`(1024/16)² = 4096` 个 work-group，只有 12 个 CU，大量时间在排队等调度

### 什么时候 local memory 才会赢？

- 矩阵更大（4096×4096 以上）
- tile 大小需要调优（16 不一定最优）
- 计算密度更高的 kernel（不只是乘加，还有复杂运算）

## 经验教训

**不要盲目用 local memory**。它的代价是 barrier 同步 + local memory 容量限制（通常 32-64KB/work-group）。先写朴素版跑通，再考虑优化，并且用 auto-tune 验证优化是否真的有效。
