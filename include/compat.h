// 平台抽象：macOS（OpenCL 1.2，Apple framework）vs Android（OpenCL 3.0，Khronos）
// 在所有源文件中用此头文件替代 <CL/cl.h>。

#ifndef COMPAT_H
#define COMPAT_H

#ifdef __APPLE__
    // macOS：使用已弃用的 Apple OpenCL framework（仅 1.2）
    #define CL_USE_DEPRECATED_OPENCL_1_2_APIS
    #include <OpenCL/cl.h>

    // OpenCL 2.0+ 类型在 Apple 1.2 中不存在（或值不同）
    typedef cl_int   cl_queue_properties;
    #ifndef CL_QUEUE_PROPERTIES
    #define CL_QUEUE_PROPERTIES        0x1093
    #endif
    #ifndef CL_QUEUE_PROFILING_ENABLE
    #define CL_QUEUE_PROFILING_ENABLE  (1 << 1)
    #endif

    // 反向移植 clCreateCommandQueueWithProperties
    static inline cl_command_queue clCreateCommandQueueWithProperties(
        cl_context ctx, cl_device_id dev,
        cl_queue_properties *props, cl_int *errcode_ret) {
        // 始终启用 profiling 以与 Android 保持开发一致
        cl_int err;
        cl_command_queue q =
            clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
        if (errcode_ret) *errcode_ret = err;
        return q;
    }

    // 反向移植 clCreateProgramWithIL（1.2 中不存在）
    #define CL_PROGRAM_IL 0x1

    // Apple GPU 上 profiling 可能不生效；若异常则返回 -1
    static inline double cl_event_duration_ms(cl_event evt) {
        cl_ulong start, end;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START,
                                sizeof(cl_ulong), &start, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,
                                sizeof(cl_ulong), &end, NULL);
        return (end > start) ? (end - start) / 1e6 : -1.0;
    }

#else
    // Android / Linux：标准 Khronos OpenCL 头文件
    #include <CL/cl.h>

    // Profiling 辅助函数（Android 上始终可用）
    static inline double cl_event_duration_ms(cl_event evt) {
        cl_ulong start, end;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START,
                                sizeof(cl_ulong), &start, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,
                                sizeof(cl_ulong), &end, NULL);
        return (end - start) / 1e6;
    }
#endif

#endif
