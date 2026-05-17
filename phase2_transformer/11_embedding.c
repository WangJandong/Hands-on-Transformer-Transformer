// ============================================================
// Transformer Step 11: Embedding Lookup + Positional Encoding
//
// Two operations that happen at the very beginning of the model:
//
// 1. Token Embedding: given token IDs [seq_len], gather rows from
//    embedding weight matrix [vocab_size, d_model].
//    out[i,:] = embed_weight[token_ids[i], :]
//
// 2. Positional Encoding: add sinusoidal position signal.
//    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
//    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
//    x[pos, :] += PE[pos, :]
//
// These are both memory-bound gather/scatter operations.
// Key optimization: use local memory for coalesced writes.
//
// Usage:
//   ./11_embedding [seq_len] [vocab_size] [d_model]
//   ./11_embedding 64 37000 512   # typical base model
//   ./11_embedding 64 10000 256   # smaller test
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "transformer.h"

#define CHECK_CL(e, m) do { \
    if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } \
} while(0)

// ============================================================
// Kernel: Embedding lookup
// Each work-item handles one (position, feature) pair.
// Reads are random (depends on token ID), writes are coalesced.
// ============================================================
static const char *K_EMBED_LOOKUP = "\n"
"__kernel void embed_lookup(__global const float *weight,          \n"
"                           __global const int *token_ids,         \n"
"                           __global float *out,                   \n"
"                           const int d_model) {                   \n"
"    int pos = get_global_id(0);  // position in sequence          \n"
"    int dim = get_global_id(1);  // feature dimension             \n"
"    int token = token_ids[pos];                                   \n"
"    out[pos * d_model + dim] = weight[token * d_model + dim];    \n"
"}                                                                 \n";

// ============================================================
// Kernel: Positional encoding addition
// Computes sinusoidal PE and adds to input in-place.
// ============================================================
static const char *K_POS_ENC_ADD = "\n"
"__kernel void pos_enc_add(__global float *x,                      \n"
"                          const int seq, const int d_model) {     \n"
"    int pos = get_global_id(0);                                   \n"
"    int dim = get_global_id(1);                                   \n"
"    if (pos >= seq || dim >= d_model) return;                     \n"
"                                                                  \n"
"    float rate = pos / pow(10000.0f, (2.0f * (dim / 2)) / (float)d_model);\n"
"    float pe;                                                     \n"
"    if (dim % 2 == 0)                                             \n"
"        pe = sin(rate);                                           \n"
"    else                                                          \n"
"        pe = cos(rate);                                           \n"
"    x[pos * d_model + dim] += pe;                                \n"
"}                                                                 \n";

// ============================================================
// Kernel: Precomputed positional encoding (lookup instead of compute)
// ============================================================
static const char *K_POS_ENC_LOOKUP = "\n"
"__kernel void pos_enc_lookup(__global const float *pe_table,       \n"
"                             __global float *x,                    \n"
"                             const int d_model) {                  \n"
"    int pos = get_global_id(0);                                    \n"
"    int dim = get_global_id(1);                                    \n"
"    if (dim >= d_model) return;                                    \n"
"    x[pos * d_model + dim] += pe_table[pos * d_model + dim];      \n"
"}                                                                  \n";

// ============================================================
// Kernel: Combined embedding lookup + PE add
// Fuses two memory-bound ops into one to halve memory traffic.
// ============================================================
static const char *K_EMBED_POS = "\n"
"__kernel void embed_pos(__global const float *weight,             \n"
"                        __global const float *pe_table,           \n"
"                        __global const int *token_ids,            \n"
"                        __global float *out,                      \n"
"                        const int d_model) {                      \n"
"    int pos = get_global_id(0);                                   \n"
"    int dim = get_global_id(1);                                   \n"
"    int token = token_ids[pos];                                   \n"
"    float emb = weight[token * d_model + dim];                   \n"
"    float pe  = pe_table[pos * d_model + dim];                   \n"
"    out[pos * d_model + dim] = emb + pe;                         \n"
"}                                                                 \n";

// ============================================================
// CPU references
// ============================================================
static void embed_cpu(const float *weight, const int *token_ids,
                      float *out, int seq, int d_model) {
    for (int p = 0; p < seq; p++) {
        int tok = token_ids[p];
        for (int d = 0; d < d_model; d++)
            out[p * d_model + d] = weight[tok * d_model + d];
    }
}

static void pos_enc_cpu(float *x, int seq, int d_model) {
    for (int pos = 0; pos < seq; pos++) {
        for (int dim = 0; dim < d_model; dim++) {
            float rate = pos / powf(10000.0f, (2.0f * (dim / 2)) / (float)d_model);
            float pe = (dim % 2 == 0) ? sinf(rate) : cosf(rate);
            x[pos * d_model + dim] += pe;
        }
    }
}

// ============================================================
// OpenCL helpers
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
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");
}

static cl_program build(const char *src, const char *opts) {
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

static double run_2d_kernel(const char *src, const char *name,
                             cl_kernel *k_out, cl_program *p_out,
                             int rows, int cols,
                             size_t wg_x, size_t wg_y) {
    cl_program p = build(src, "");
    cl_int err;
    cl_kernel k = clCreateKernel(p, name, &err);
    CHECK_CL(err, "k");

    size_t g[2] = {align_up(rows, wg_x), align_up(cols, wg_y)};
    size_t l[2] = {wg_x, wg_y};
    *k_out = k;
    *p_out = p;

    // Warmup
    for (int i = 0; i < 5; i++)
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    // Timed
    cl_event evt;
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(queue);

    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms = (e - s) / 1e6;
    clReleaseEvent(evt);

    return ms;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int seq = 64, vocab = 1000, d_model = 512;
    if (argc > 1) seq    = atoi(argv[1]);
    if (argc > 2) vocab  = atoi(argv[2]);
    if (argc > 3) d_model = atoi(argv[3]);

    printf("=== Embedding: seq=%d vocab=%d d_model=%d ===\n", seq, vocab, d_model);
    printf("Embedding table: %d×%d = %.1f MB\n\n",
           vocab, d_model, (double)vocab * d_model * sizeof(float) / 1024.0 / 1024.0);

    // Allocate
    float *weight = rand_float_array(vocab * d_model);
    int   *tokens = malloc(seq * sizeof(int));
    float *out_cpu = malloc(seq * d_model * sizeof(float));
    float *out_gpu = malloc(seq * d_model * sizeof(float));
    float *pe_table = malloc(seq * d_model * sizeof(float));

    // Random token IDs in [0, vocab)
    for (int i = 0; i < seq; i++) tokens[i] = rand() % vocab;

    // Precompute PE table
    for (int pos = 0; pos < seq; pos++) {
        for (int dim = 0; dim < d_model; dim++) {
            float rate = pos / powf(10000.0f, (2.0f * (dim / 2)) / (float)d_model);
            pe_table[pos * d_model + dim] = (dim % 2 == 0) ? sinf(rate) : cosf(rate);
        }
    }

    // CPU reference: embedding + PE
    embed_cpu(weight, tokens, out_cpu, seq, d_model);
    pos_enc_cpu(out_cpu, seq, d_model);

    cl_init();
    char dname[256];
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Device: %s\n\n", dname);

    cl_int err;
    cl_mem d_weight  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  vocab * d_model * sizeof(float), NULL, &err);
    cl_mem d_tokens  = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  seq * sizeof(int), NULL, &err);
    cl_mem d_out     = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * d_model * sizeof(float), NULL, &err);
    cl_mem d_pe      = clCreateBuffer(ctx, CL_MEM_READ_ONLY,  seq * d_model * sizeof(float), NULL, &err);

    clEnqueueWriteBuffer(queue, d_weight, CL_TRUE, 0, vocab * d_model * sizeof(float), weight, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_tokens, CL_TRUE, 0, seq * sizeof(int), tokens, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_pe,     CL_TRUE, 0, seq * d_model * sizeof(float), pe_table, 0, NULL, NULL);

    // ============================================================
    // Benchmark: Separate embedding + PE
    // ============================================================
    printf("=== Separate kernel launches ===\n\n");
    printf("  %-28s %10s %10s\n", "Operation", "Time(us)", "BW(GB/s)");
    printf("  %-28s %10s %10s\n", "─────────", "───────", "────────");

    // --- Embedding lookup ---
    cl_program p_emb; cl_kernel k_emb;
    double ms_emb = run_2d_kernel(K_EMBED_LOOKUP, "embed_lookup",
                                   &k_emb, &p_emb, seq, d_model, 16, 16);
    clSetKernelArg(k_emb, 0, sizeof(cl_mem), &d_weight);
    clSetKernelArg(k_emb, 1, sizeof(cl_mem), &d_tokens);
    clSetKernelArg(k_emb, 2, sizeof(cl_mem), &d_out);
    clSetKernelArg(k_emb, 3, sizeof(int), &d_model);

    // Re-run with args set
    {
        size_t g[2] = {align_up(seq, 16), align_up(d_model, 16)};
        size_t l[2] = {16, 16};
        for (int i = 0; i < 5; i++)
            clEnqueueNDRangeKernel(queue, k_emb, 2, NULL, g, l, 0, NULL, NULL);
        clFinish(queue);
        cl_event evt;
        clEnqueueNDRangeKernel(queue, k_emb, 2, NULL, g, l, 0, NULL, &evt);
        clFinish(queue);
        cl_ulong s, e;
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
        clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
        ms_emb = (e - s) / 1e6;
        clReleaseEvent(evt);
    }
    clReleaseKernel(k_emb); clReleaseProgram(p_emb);

    double bw_emb = (seq * d_model * sizeof(float) * 2) / (ms_emb / 1000.0) / 1e9;
    printf("  %-28s %9.0fus %9.2f\n", "Embedding lookup", ms_emb * 1000, bw_emb);

    // --- Positional encoding (lookup table) ---
    cl_program p_pe; cl_kernel k_pe;
    run_2d_kernel(K_POS_ENC_LOOKUP, "pos_enc_lookup",
                  &k_pe, &p_pe, seq, d_model, 16, 16);
    clSetKernelArg(k_pe, 0, sizeof(cl_mem), &d_pe);
    clSetKernelArg(k_pe, 1, sizeof(cl_mem), &d_out);
    clSetKernelArg(k_pe, 2, sizeof(int), &d_model);

    cl_event evt;
    size_t g[2] = {align_up(seq, 16), align_up(d_model, 16)};
    size_t l[2] = {16, 16};
    for (int i = 0; i < 5; i++)
        clEnqueueNDRangeKernel(queue, k_pe, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);
    clEnqueueNDRangeKernel(queue, k_pe, 2, NULL, g, l, 0, NULL, &evt);
    clFinish(queue);
    cl_ulong s, e;
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s, NULL);
    clGetEventProfilingInfo(evt, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e, NULL);
    double ms_pe_add = (e - s) / 1e6;
    clReleaseEvent(evt);
    clReleaseKernel(k_pe); clReleaseProgram(p_pe);

    double bw_pe = (seq * d_model * sizeof(float) * 3) / (ms_pe_add / 1000.0) / 1e9;
    double ms_sep_total = ms_emb + ms_pe_add;
    printf("  %-28s %9.0fus %9.2f\n", "PE add (lookup)", ms_pe_add * 1000, bw_pe);
    printf("  %-28s %9s %9s\n", "───", "───", "───");
    printf("  %-28s %9.0fus\n", "Total (separate)", ms_sep_total * 1000);

    // Verify
    clEnqueueReadBuffer(queue, d_out, CL_TRUE, 0, seq * d_model * sizeof(float), out_gpu, 0, NULL, NULL);
    float max_err; int err_cnt;
    compare_arrays(out_cpu, out_gpu, seq * d_model, &max_err, &err_cnt);
    printf("\n  Verification: max_err=%.6f, errors=%d  %s\n",
           max_err, err_cnt, err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Fused: embedding lookup + PE in one kernel
    // ============================================================
    printf("\n=== Fused kernel (embed + PE in one pass) ===\n\n");

    // Zero output buffer first
    float *zero_buf = calloc(seq * d_model, sizeof(float));
    clEnqueueWriteBuffer(queue, d_out, CL_TRUE, 0, seq * d_model * sizeof(float), zero_buf, 0, NULL, NULL);
    free(zero_buf);

    cl_program p_fused; cl_kernel k_fused;
    run_2d_kernel(K_EMBED_POS, "embed_pos",
                  &k_fused, &p_fused, seq, d_model, 16, 16);
    clSetKernelArg(k_fused, 0, sizeof(cl_mem), &d_weight);
    clSetKernelArg(k_fused, 1, sizeof(cl_mem), &d_pe);
    clSetKernelArg(k_fused, 2, sizeof(cl_mem), &d_tokens);
    clSetKernelArg(k_fused, 3, sizeof(cl_mem), &d_out);
    clSetKernelArg(k_fused, 4, sizeof(int), &d_model);

    for (int i = 0; i < 5; i++)
        clEnqueueNDRangeKernel(queue, k_fused, 2, NULL, g, l, 0, NULL, NULL);
    clFinish(queue);

    cl_event evt2;
    clEnqueueNDRangeKernel(queue, k_fused, 2, NULL, g, l, 0, NULL, &evt2);
    clFinish(queue);

    cl_ulong s2, e2;
    clGetEventProfilingInfo(evt2, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &s2, NULL);
    clGetEventProfilingInfo(evt2, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &e2, NULL);
    double ms_fused = (e2 - s2) / 1e6;
    clReleaseEvent(evt2);
    clReleaseKernel(k_fused); clReleaseProgram(p_fused);

    double bw_fused = (seq * d_model * sizeof(float) * 3) / (ms_fused / 1000.0) / 1e9;
    double speedup = ms_sep_total / ms_fused;

    printf("  Fused embed+PE: %.0f us (%.2f GB/s)\n", ms_fused * 1000, bw_fused);
    printf("  Separate:       %.0f us\n", ms_sep_total * 1000);
    printf("  Speedup:        %.2fx\n\n", speedup);
    printf("  Note: fusion saves one round-trip to global memory\n");
    printf("  (read weight + read PE + write output) vs\n");
    printf("  (read weight + write) + (read output + read PE + write)\n");

    // Verify fused result
    clEnqueueReadBuffer(queue, d_out, CL_TRUE, 0, seq * d_model * sizeof(float), out_gpu, 0, NULL, NULL);
    compare_arrays(out_cpu, out_gpu, seq * d_model, &max_err, &err_cnt);
    printf("  Verification: max_err=%.6f, errors=%d  %s\n",
           max_err, err_cnt, err_cnt == 0 ? "PASS" : "FAIL");

    // ============================================================
    // Scale test: vary vocab size
    // ============================================================
    printf("\n=== Vocab Size Scaling (seq=%d, d_model=%d) ===\n\n", seq, d_model);
    printf("Note: embedding lookup is O(1) w.r.t. vocab size\n");
    printf("  %-12s %10s %10s\n", "vocab", "Time(us)", "BW(GB/s)");
    printf("  %-12s %10s %10s\n", "─────", "───────", "────────");

    int v_sizes[] = {1000, 5000, 10000, 37000, 50000};
    for (int i = 0; i < 5; i++) {
        int vs = v_sizes[i];

        // Create new weight buffer
        float *vw = rand_float_array(vs * d_model);
        cl_mem d_vw = clCreateBuffer(ctx, CL_MEM_READ_ONLY, vs * d_model * sizeof(float), NULL, &err);
        clEnqueueWriteBuffer(queue, d_vw, CL_TRUE, 0, vs * d_model * sizeof(float), vw, 0, NULL, NULL);

        cl_program p; cl_kernel k;
        run_2d_kernel(K_EMBED_LOOKUP, "embed_lookup", &k, &p, seq, d_model, 16, 16);
        clSetKernelArg(k, 0, sizeof(cl_mem), &d_vw);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_tokens);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 3, sizeof(int), &d_model);

        for (int j = 0; j < 3; j++)
            clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
        clFinish(queue);

        cl_event ev;
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, &ev);
        clFinish(queue);
        cl_ulong ss, ee;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &ss, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &ee, NULL);
        double ms = (ee - ss) / 1e6;
        clReleaseEvent(ev);
        clReleaseKernel(k); clReleaseProgram(p);

        double bw = (seq * d_model * sizeof(float) * 2) / (ms / 1000.0) / 1e9;
        printf("  %-12d %9.0fus %9.2f\n", vs, ms * 1000, bw);

        clReleaseMemObject(d_vw);
        free(vw);
    }

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"embedding\",\"seq\":%d,\"vocab\":%d,\"d_model\":%d,"
           "\"separate_us\":%.0f,\"fused_us\":%.0f,\"speedup\":%.2f}\n",
           seq, vocab, d_model, ms_sep_total * 1000, ms_fused * 1000, speedup);

    // Cleanup
    clReleaseMemObject(d_weight); clReleaseMemObject(d_tokens);
    clReleaseMemObject(d_out); clReleaseMemObject(d_pe);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(weight); free(tokens); free(out_cpu); free(out_gpu); free(pe_table);

    return (err_cnt == 0) ? 0 : 1;
}
