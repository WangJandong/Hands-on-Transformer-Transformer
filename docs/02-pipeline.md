# 多 Kernel 流水线

## 问题：多个 kernel 之间怎么传数据？

如果每次都拷回 host：

```
❌ 低效: 每个 kernel 结果拷回 host，改完再拷上去
   GPU: [K1] ═══╗         ╔══ [K2] ═══╗         ╔══ [K3]
               ║  拷回    ║           ║  拷回    ║
   Host:       ║  host    ║           ║  host    ║
               ║  再上传   ║           ║  再上传   ║
   PCIe 带宽 ~30 GB/s（手机这边是共享内存所以更快，但仍有开销）
```

## 方案：Event 链

```
✅ Event 流水线:
   GPU: [brightness] ─evt─► [blur] ─evt─► [sharpen] ─► 一次拷回
   
   中间 buffer (buf_t1, buf_t2) 永远不离开 GPU
   三个 kernel 接连提交，GPU 自己管理依赖
```

## 关键代码

```c
// 定义 event
cl_event evt_bright, evt_blur, evt_sharp;

// Step 1: brightness — 无依赖 (0 个等待 event)
clEnqueueNDRangeKernel(queue, k_bright, 1, NULL, &global, &local,
                       0, NULL,          // 不等任何 event
                       &evt_bright);     // 输出这个 event

// Step 2: blur — 等 brightness 写完
clEnqueueNDRangeKernel(queue, k_blur,    2, NULL, &global2, &local2,
                       1, &evt_bright,  // 等 1 个 event: evt_bright
                       &evt_blur);      // 输出 evt_blur

// Step 3: sharpen — 等 blur 写完
clEnqueueNDRangeKernel(queue, k_sharp,   1, NULL, &global, &local,
                       1, &evt_blur,    // 等 evt_blur
                       &evt_sharp);     // 输出 evt_sharp
clFinish(queue);
```

参数说明：
- `cl_uint num_events_in_wait_list` — 要等几个 event
- `const cl_event *event_wait_list` — 等哪些 event
- `cl_event *event` — 本次执行的 event 输出（给后续 kernel 用）

## Profiling 时间线

用 event profiling 可以看每个 kernel 的实际开始/结束时间：

```c
cl_ulong t0, t1, t2, t3;
clGetEventProfilingInfo(evt_bright, CL_PROFILING_COMMAND_START, ..., &t0, ...);
clGetEventProfilingInfo(evt_bright, CL_PROFILING_COMMAND_END,   ..., &t1, ...);
clGetEventProfilingInfo(evt_blur,   CL_PROFILING_COMMAND_END,   ..., &t2, ...);
clGetEventProfilingInfo(evt_sharp,  CL_PROFILING_COMMAND_END,   ..., &t3, ...);
```

## Adreno 830 实测 (2048×2048 图像)

```
Kernel        Duration    Cumulative
─────────     ────────    ──────────
brightness     0.650 ms    0.650 ms
blur           0.679 ms    1.329 ms    ← 等 brightness 写完 buf_t1
sharpen        0.649 ms    1.978 ms    ← 等 blur 写完 buf_t2
──────────────────────────────────
Total                    1.978 ms
```

三个 kernel 总共不到 2ms。中间结果 `buf_t1` 和 `buf_t2` 从来没离开过 GPU。

## 适用场景

- 图像/视频处理流水线
- 深度学习推理（逐层执行，中间 activation 不离开 GPU）
- 任何需要多步变换的数据处理

## 注意事项

- **不要等太久再 release event**：event 占用 driver 资源，用完就 `clReleaseEvent`
- **buffer 标记为 READ_WRITE**：中间 buffer 既读又写，不能用 READ_ONLY 或 WRITE_ONLY
- **kernel 源码一起编译**：把所有 kernel 源码拼成一个 string 传给 `clCreateProgramWithSource`，一次编译得到所有 kernel，避免重复编译开销
