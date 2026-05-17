# 性能调优

## 调优的三个维度

```
1. Workgroup Size  — 一个 work-group 里多少个 work-item
2. 向量化          — float vs float2 vs float4
3. 算法选择        — 是否用 local memory，是否分块
```

没有通用最优值，**每个 kernel 在自己的设备上跑 auto-tune**。

## 1. Workgroup Size 扫描

同一个 reduction kernel，只改 workgroup 大小：

```
Adreno 830: Reduction 16M elements

WG Size    Time (ms)    BW (GB/s)
───────    ─────────    ─────────
   32       5.216 ms      12.9
   64       2.944 ms      22.8
  128       1.991 ms      33.7    ◄ 最优
  256       2.113 ms      31.8
  512       2.030 ms      33.1
 1024       2.294 ms      29.3
```

**规律**：
- 太小 (32)：每个 CU 上 wavefront 不够多，隐藏不了内存延迟
- 太大 (1024)：寄存器压力大，每个 CU 能同时跑的 work-group 变少（occupancy 下降）
- 128 是甜点

> Adreno 830 有 12 个 CU，Max WorkGroup=1024。以 WG=128 为例，最多可以有 `12 × (1024/128) = 96` 个 work-group 同时跑。

### Auto-tune 写法

```c
int wg_sizes[] = {32, 64, 128, 256, 512, 1024};
for (int i = 0; i < 6; i++) {
    double ms = run_kernel(wg_sizes[i]);
    printf("WG=%d: %.3f ms\n", wg_sizes[i], ms);
}
```

但不同 kernel 最优值不同：

```
Matvec float4 WG auto-tune:
   32 → 7.2ms
   64 → 7.5ms
  128 → 6.7ms
  256 → 6.5ms
  512 → 7.5ms
 1024 → 4.3ms    ◄ 最优（和 reduction 的 128 完全不同!）
```

**结论：不存在通用最优值。**

## 2. 向量化 (float4)

GPU 的 load/store 单元是 128bit 宽的。一次 `float4` load 利用全部带宽，而 4 次 `float` load 只用了 1/4。

```
标量版 (scalar):
  for (c = 0; c < cols; c++)
      sum += mat[row * cols + c] * vec[c];
  // 每次循环: 1 次 32-bit load × 2 + 1 次 FMA
  // 内存带宽利用率 ~25%

向量化版 (float4):
  float4 sum = (float4)(0);
  for (c = 0; c < cols/4; c++)
      sum += mat[row * (cols/4) + c] * vec[c];
  // 每次循环: 1 次 128-bit load × 2 + 1 次 vec4 FMA
  // 内存带宽利用率 ~100%
```

### Adreno 830 实测

```
Matvec 4096×4096:

  scalar    29.376 ms     2.3 GB/s
  float4     7.362 ms     9.1 GB/s   (4.0x 加速!)
```

正好 4x，理论极限的加速比。

## 3. 内存带宽换算

衡量 kernel 是否 memory-bound：

```
BW = 读取字节数 / 执行时间

Reduction 16M float: 64MB / 1.991ms = 33.7 GB/s
        └─ Adreno 830 的理论带宽 ~60 GB/s
        └─ 达到了 ~56% 利用率，还不错

Matvec scalar:  4096×4096×4B / 29.376ms = 2.3 GB/s
        └─ 很糟糕，因为标量 load 只用了 1/4 带宽

Matvec float4:  4096×4096×4B / 7.362ms = 9.1 GB/s
        └─ 4x 提升，但仍低于理论值，因为计算也有开销
```

## 调优速查

| 手段 | 适用场景 | 效果 (Adreno 830) |
|------|----------|-------------------|
| WG auto-tune | 所有 kernel | 32→128 有 2.6x 提升 |
| float4 向量化 | 内存密集型（matmul, reduction）| **4.0x** |
| local memory | 数据重复读取、组内共享 | 1024 矩阵下无效果 |
| 减少分支 | 所有 kernel | 视情况 |
| 循环展开 | 简单循环 | 编译器的 `#pragma unroll` |

## 经验

1. **先跑通再优化**：正确性 > 性能
2. **profile 驱动**：不要猜，实测每个改动
3. **同一 kernel 不同参数要 auto-tune**：没有魔法数字
4. **向量化是性价比最高的优化**：通常改动最小，收益最大
