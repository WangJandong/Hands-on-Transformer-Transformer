// Platform abstraction: macOS (OpenCL 1.2, Apple framework) vs Android (OpenCL 3.0, Khronos)
// Include this instead of <CL/cl.h> in all source files.

#ifndef COMPAT_H
#define COMPAT_H

#ifdef __APPLE__
    // macOS: use deprecated Apple OpenCL framework (1.2 only)
    #define CL_USE_DEPRECATED_OPENCL_1_2_APIS
    #include <OpenCL/cl.h>

    // OpenCL 2.0+ types not in Apple's 1.2 (or with different values)
    typedef cl_int   cl_queue_properties;
    #ifndef CL_QUEUE_PROPERTIES
    #define CL_QUEUE_PROPERTIES        0x1093
    #endif
    #ifndef CL_QUEUE_PROFILING_ENABLE
    #define CL_QUEUE_PROFILING_ENABLE  (1 << 1)
    #endif

    // Backport clCreateCommandQueueWithProperties
    static inline cl_command_queue clCreateCommandQueueWithProperties(
        cl_context ctx, cl_device_id dev,
        cl_queue_properties *props, cl_int *errcode_ret) {
        // Always enable profiling for dev parity with Android
        cl_int err;
        cl_command_queue q =
            clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
        if (errcode_ret) *errcode_ret = err;
        return q;
    }

    // Backport clCreateProgramWithIL (not present in 1.2)
    #define CL_PROGRAM_IL 0x1

    // Profiling may not work on Apple GPU; helper returns -1 if broken
    static inline double cl_event_duration_ms(cl_event evt) {
        cl_ulong start, end;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START,
                                sizeof(cl_ulong), &start, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END,
                                sizeof(cl_ulong), &end, NULL);
        return (end > start) ? (end - start) / 1e6 : -1.0;
    }

#else
    // Android / Linux: standard Khronos OpenCL headers
    #include <CL/cl.h>

    // Profiling helper (always works on Android)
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
