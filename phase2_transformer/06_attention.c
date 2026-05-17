// ============================================================
// Transformer Step 6: Scaled Dot-Product Attention (single head)
//
// Attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V
//
// Q: [seq_q, d_k]    K: [seq_k, d_k]    V: [seq_k, d_v]
//
// Steps:
//   1. GEMM: scores = Q × K^T / sqrt(d_k)   → [seq_q, seq_k]
//   2. (Optional) causal mask: zero out upper triangle
//   3. Softmax per row of scores
//   4. GEMM: output = softmax(scores) × V    → [seq_q, d_v]
//
// For step 1, we use a special "GEMM with B transposed" kernel
// to avoid an explicit transpose of K.
//
// Usage:
//   ./06_attention [seq_q] [seq_k] [d_k] [d_v]
//   ./06_attention 64 64 64 64
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "transformer.h"
#include "transform_kernels.h"

#define CHECK_CL(e, m) do { \
    if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } \
} while(0)

// ============================================================
// Kernel: Q × K^T  (A normal, B transposed)
// C[i,j] = sum_k A[i,k] * B[j,k] / scale
// Optionally applies causal mask: zero where j > i (upper triangle)
// ============================================================
#define KERNEL_QK_TRANSPOSE \
"__kernel void qk_transpose(__global const float *A,               \n" \
"                           __global const float *B,               \n" \
"                           __global float *C,                     \n" \
"                           const int M, const int N, const int K, \n" \
"                           const float scale,                     \n" \
"                           const int causal) {                    \n" \
"    int i = get_global_id(0);  // row in A (query)               \n" \
"    int j = get_global_id(1);  // row in B (key)                 \n" \
"    if (i >= M || j >= N) return;                                 \n" \
"                                                                  \n" \
"    // Causal mask: j > i means position j attends to future i    \n" \
"    // Wait, for self-attention causal: position i can only       \n" \
"    // attend to positions j <= i                                 \n" \
"    if (causal && j > i) {                                        \n" \
"        C[i * N + j] = -INFINITY;                                \n" \
"        return;                                                   \n" \
"    }                                                             \n" \
"                                                                  \n" \
"    float sum = 0.0f;                                             \n" \
"    for (int k = 0; k < K; k++)                                   \n" \
"        sum += A[i * K + k] * B[j * K + k];                     \n" \
"    C[i * N + j] = sum * scale;                                   \n" \
"}                                                                 \n"

// ============================================================
// CPU reference attention
// ============================================================
static void attention_cpu(const float *Q, const float *K, const float *V,
                          float *out, int seq_q, int seq_k, int d_k, int d_v,
                          float scale, int causal) {
    int scores_n = seq_q * seq_k;
    float *scores = malloc(scores_n * sizeof(float));
    float *probs  = malloc(scores_n * sizeof(float));

    // Q × K^T / scale
    for (int i = 0; i < seq_q; i++) {
        for (int j = 0; j < seq_k; j++) {
            if (causal && j > i) {
                scores[i * seq_k + j] = -INFINITY;
            } else {
                float s = 0.0f;
                for (int k = 0; k < d_k; k++)
                    s += Q[i * d_k + k] * K[j * d_k + k];
                scores[i * seq_k + j] = s * scale;
            }
        }
    }

    // Softmax per row
    for (int i = 0; i < seq_q; i++) {
        float m = scores[i * seq_k];
        for (int j = 1; j < seq_k; j++)
            if (scores[i * seq_k + j] > m) m = scores[i * seq_k + j];

        float sum = 0.0f;
        for (int j = 0; j < seq_k; j++) {
            float v = expf(scores[i * seq_k + j] - m);
            probs[i * seq_k + j] = v;
            sum += v;
        }
        for (int j = 0; j < seq_k; j++)
            probs[i * seq_k + j] /= sum;
    }

    // probs × V
    for (int i = 0; i < seq_q; i++) {
        for (int j = 0; j < d_v; j++) {
            float s = 0.0f;
            for (int k = 0; k < seq_k; k++)
                s += probs[i * seq_k + k] * V[k * d_v + j];
            out[i * d_v + j] = s;
        }
    }

    free(scores); free(probs);
}

// ============================================================
// OpenCL setup
// ============================================================
static cl_context ctx;
static cl_command_queue queue;
static cl_device_id dev;

static void cl_init(void) {
    cl_int err;
    cl_platform_id plat;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    queue = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0},
        &err);
    CHECK_CL(err, "q");
}

static cl_program build_prog(const char *src, const char *opts) {
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz;
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz + 1);
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz] = 0;
        fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }
    return p;
}

// ============================================================
// Run GEMM (A × B, regular)
// ============================================================
static double run_gemm(cl_mem A, cl_mem B, cl_mem C,
                       int M, int N, int K,
                       int tile, size_t wg_x, size_t wg_y) {
    char opts[128];
    snprintf(opts, sizeof(opts), "-DTILE_Y=%d -DTILE_K=%d -DTILE_X=%d",
             tile, tile, tile);

    cl_program prog = build_prog(KERNEL_GEMM_TILED, opts);
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "gemm_tiled", &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &A), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &B), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &C), "a2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "a3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "a4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "a5");

    size_t g[2] = {align_up(M, wg_x), align_up(N, wg_y)};
    size_t l[2] = {wg_x, wg_y};

    for (int i = 0; i < 3; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(queue);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

// ============================================================
// Run Q×K^T (with optional causal mask)
// ============================================================
static double run_qk_transpose(cl_mem d_Q, cl_mem d_K, cl_mem d_scores,
                                int M, int N, int K, float scale, int causal) {
    cl_program prog = build_prog(KERNEL_QK_TRANSPOSE, "");
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "qk_transpose", &err);
    CHECK_CL(err, "k");

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &d_Q), "qk0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &d_K), "qk1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &d_scores), "qk2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "qk3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "qk4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "qk5");
    CHECK_CL(clSetKernelArg(k, 6, sizeof(float), &scale), "qk6");
    CHECK_CL(clSetKernelArg(k, 7, sizeof(int), &causal), "qk7");

    size_t g[2] = {align_up(M, 16), align_up(N, 16)};
    size_t l[2] = {16, 16};

    for (int i = 0; i < 3; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(queue);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

// ============================================================
// Run fused softmax
// ============================================================
static double run_softmax(cl_mem in, cl_mem out, int rows, int cols) {
    cl_program prog = build_prog(KERNEL_SOFTMAX_FUSED, "");
    cl_int err;
    cl_kernel k = clCreateKernel(prog, "softmax_fused", &err);
    CHECK_CL(err, "k");

    int lsz = 32;
    while (lsz < cols) lsz *= 2;
    if (lsz > 256) lsz = 256;

    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "s0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "s1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &cols), "s2");

    size_t g = rows * lsz, l = lsz;

    for (int i = 0; i < 3; i++)
        clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clFinish(queue);

    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, &evt);
    clFinish(queue);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;

    clReleaseEvent(evt);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    return ms;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int seq_q = 64, seq_k = 64, d_k = 64, d_v = 64;
    if (argc > 1) seq_q = atoi(argv[1]);
    if (argc > 2) seq_k = atoi(argv[2]);
    if (argc > 3) d_k   = atoi(argv[3]);
    if (argc > 4) d_v   = atoi(argv[4]);

    float scale = 1.0f / sqrtf((float)d_k);

    printf("=== Scaled Dot-Product Attention ===\n");
    printf("Q:[%d,%d] K:[%d,%d] V:[%d,%d]  scale=1/sqrt(%d)=%.4f\n\n",
           seq_q, d_k, seq_k, d_k, seq_k, d_v, d_k, scale);

    // Allocate
    float *Q = rand_float_array(seq_q * d_k);
    float *K = rand_float_array(seq_k * d_k);
    float *V = rand_float_array(seq_k * d_v);
    float *out_cpu = malloc(seq_q * d_v * sizeof(float));
    float *out_gpu = malloc(seq_q * d_v * sizeof(float));

    // CPU reference (no causal mask for encoder self-attention)
    attention_cpu(Q, K, V, out_cpu, seq_q, seq_k, d_k, d_v, scale, 0);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    // GPU buffers
    cl_int err;
    cl_mem d_Q  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  seq_q * d_k * sizeof(float), NULL, &err);
    cl_mem d_K  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  seq_k * d_k * sizeof(float), NULL, &err);
    cl_mem d_V  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  seq_k * d_v * sizeof(float), NULL, &err);
    cl_mem d_S  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq_q * seq_k * sizeof(float), NULL, &err);
    cl_mem d_P  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq_q * seq_k * sizeof(float), NULL, &err);
    cl_mem d_O  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq_q * d_v * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf");

    clEnqueueWriteBuffer(queue, d_Q, CL_TRUE, 0, seq_q * d_k * sizeof(float), Q, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_K, CL_TRUE, 0, seq_k * d_k * sizeof(float), K, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_V, CL_TRUE, 0, seq_k * d_v * sizeof(float), V, 0, NULL, NULL);

    // ============================================================
    // Benchmark: full attention pipeline
    // ============================================================
    printf("  %-22s %10s %10s %10s\n", "Stage", "Time(us)", "GFLOPS", "% of total");
    printf("  %-22s %10s %10s %10s\n", "─────", "───────", "──────", "──────────");

    // Step 1: Q × K^T
    double ms_qk = run_qk_transpose(d_Q, d_K, d_S, seq_q, seq_k, d_k, scale, 0);
    double qk_gflops = 2.0 * seq_q * seq_k * d_k / (ms_qk / 1000.0) / 1e9;
    printf("  %-22s %9.0fus %9.1f\n", "1. Q×K^T", ms_qk * 1000, qk_gflops);

    // Step 2: Softmax
    double ms_sm = run_softmax(d_S, d_P, seq_q, seq_k);
    printf("  %-22s %9.0fus %9s\n", "2. Softmax", ms_sm * 1000, "-");

    // Step 3: probs × V
    double ms_pv = run_gemm(d_P, d_V, d_O, seq_q, d_v, seq_k, 16, 16, 16);
    double pv_gflops = 2.0 * seq_q * seq_k * d_v / (ms_pv / 1000.0) / 1e9;
    printf("  %-22s %9.0fus %9.1f\n", "3. Attn×V", ms_pv * 1000, pv_gflops);

    double ms_total = ms_qk + ms_sm + ms_pv;
    double total_gflops = 2.0 * seq_q * seq_k * (d_k + d_v) / (ms_total / 1000.0) / 1e9;
    printf("  %-22s %9s %9s %9s\n", "───", "───", "───", "───");
    printf("  %-22s %9.0fus %9.1f %9s\n",
           "Total Attention", ms_total * 1000, total_gflops, "");
    printf("  %-22s %9.0fus %9s %8.0f%%\n",
           "  Q×K^T", ms_qk * 1000, "", ms_qk / ms_total * 100);
    printf("  %-22s %9.0fus %9s %8.0f%%\n",
           "  Softmax", ms_sm * 1000, "", ms_sm / ms_total * 100);
    printf("  %-22s %9.0fus %9s %8.0f%%\n",
           "  Attn×V", ms_pv * 1000, "", ms_pv / ms_total * 100);

    // Verify
    clEnqueueReadBuffer(queue, d_O, CL_TRUE, 0, seq_q * d_v * sizeof(float),
                        out_gpu, 0, NULL, NULL);
    float max_err; int err_cnt;
    compare_arrays(out_cpu, out_gpu, seq_q * d_v, &max_err, &err_cnt);
    printf("\n  Verification: max_err=%.6f, errors=%d %s\n",
           max_err, err_cnt, err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // With causal mask (decoder self-attention)
    // ============================================================
    printf("\n=== With Causal Mask (decoder self-attention) ===\n\n");

    // Recompute CPU with causal mask
    attention_cpu(Q, K, V, out_cpu, seq_q, seq_k, d_k, d_v, scale, 1);

    double ms_qk_c = run_qk_transpose(d_Q, d_K, d_S, seq_q, seq_k, d_k, scale, 1);
    double ms_sm_c = run_softmax(d_S, d_P, seq_q, seq_k);
    double ms_pv_c = run_gemm(d_P, d_V, d_O, seq_q, d_v, seq_k, 16, 16, 16);
    double ms_c_total = ms_qk_c + ms_sm_c + ms_pv_c;

    clEnqueueReadBuffer(queue, d_O, CL_TRUE, 0, seq_q * d_v * sizeof(float),
                        out_gpu, 0, NULL, NULL);
    compare_arrays(out_cpu, out_gpu, seq_q * d_v, &max_err, &err_cnt);

    printf("  Q×K^T (causal): %8.0fus\n", ms_qk_c * 1000);
    printf("  Softmax:         %8.0fus\n", ms_sm_c * 1000);
    printf("  Attn×V:          %8.0fus\n", ms_pv_c * 1000);
    printf("  Total:           %8.0fus  (%s)\n", ms_c_total * 1000,
           err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Sequence length scaling
    // ============================================================
    printf("\n=== Sequence Length Scaling (d_k=%d, d_v=%d) ===\n\n", d_k, d_v);
    printf("  %-8s %12s %12s %12s\n", "seq_len", "QK^T(us)", "Softmax(us)", "AttnV(us)");
    printf("  %-8s %12s %12s %12s\n", "───────", "───────", "───────", "───────");

    for (int sl = 16; sl <= 256; sl *= 2) {
        size_t qb = sl * d_k * sizeof(float);
        size_t kb = sl * d_k * sizeof(float);
        size_t vb = sl * d_v * sizeof(float);
        size_t sb = sl * sl * sizeof(float);
        size_t ob = sl * d_v * sizeof(float);

        float *tQ = rand_float_array(sl * d_k);
        float *tK = rand_float_array(sl * d_k);
        float *tV = rand_float_array(sl * d_v);

        cl_mem t_dQ = clCreateBuffer(ctx, CL_MEM_READ_ONLY, qb, NULL, &err);
        cl_mem t_dK = clCreateBuffer(ctx, CL_MEM_READ_ONLY, kb, NULL, &err);
        cl_mem t_dV = clCreateBuffer(ctx, CL_MEM_READ_ONLY, vb, NULL, &err);
        cl_mem t_dS = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sb, NULL, &err);
        cl_mem t_dP = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sb, NULL, &err);
        cl_mem t_dO = clCreateBuffer(ctx, CL_MEM_READ_WRITE, ob, NULL, &err);

        clEnqueueWriteBuffer(queue, t_dQ, CL_TRUE, 0, qb, tQ, 0, NULL, NULL);
        clEnqueueWriteBuffer(queue, t_dK, CL_TRUE, 0, kb, tK, 0, NULL, NULL);
        clEnqueueWriteBuffer(queue, t_dV, CL_TRUE, 0, vb, tV, 0, NULL, NULL);

        double m_qk = run_qk_transpose(t_dQ, t_dK, t_dS, sl, sl, d_k, scale, 0);
        double m_sm = run_softmax(t_dS, t_dP, sl, sl);
        double m_pv = run_gemm(t_dP, t_dV, t_dO, sl, d_v, sl, 16, 16, 16);

        printf("  %-8d %11.0fus %11.0fus %11.0fus\n",
               sl, m_qk * 1000, m_sm * 1000, m_pv * 1000);

        clReleaseMemObject(t_dQ); clReleaseMemObject(t_dK);
        clReleaseMemObject(t_dV); clReleaseMemObject(t_dS);
        clReleaseMemObject(t_dP); clReleaseMemObject(t_dO);
        free(tQ); free(tK); free(tV);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"attention\",\"seq_q\":%d,\"seq_k\":%d,\"d_k\":%d,\"d_v\":%d,"
           "\"qk_us\":%.0f,\"softmax_us\":%.0f,\"attnv_us\":%.0f,\"total_us\":%.0f}\n",
           seq_q, seq_k, d_k, d_v,
           ms_qk * 1000, ms_sm * 1000, ms_pv * 1000, ms_total * 1000);

    // Cleanup
    clReleaseMemObject(d_Q); clReleaseMemObject(d_K); clReleaseMemObject(d_V);
    clReleaseMemObject(d_S); clReleaseMemObject(d_P); clReleaseMemObject(d_O);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(Q); free(K); free(V); free(out_cpu); free(out_gpu);

    return (err_cnt == 0) ? 0 : 1;
}
