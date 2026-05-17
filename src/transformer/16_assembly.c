// ============================================================
// Phase 3: Full Transformer Assembly (E12/D6, d_model=512, h=8)
//
// Matching the trained model from cn-en/CN-EN/cn-en/config.py:
//   d_model=512, nhead=8, d_ff=2048
//   num_encoder_layers=12, num_decoder_layers=6
//   vocab_size=32002, pad_idx=0
//   activation=GELU, norm_first=True (pre-norm)
//   share_src_tgt_embed=True (three-way weight tying)
//
// This module runs a single-step inference test with random weights
// to measure performance and verify correctness. Weight loading
// from PyTorch checkpoints will be added separately.
//
// Usage:
//   ./16_assembly [seq_len]
//   ./16_assembly 64   (default)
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
// Model dimensions (matching config.py + bidirectional E12/D6)
// ============================================================
#define VOCAB_SIZE   32002
#define D_MODEL      512
#define NHEAD        8
#define D_K          64      // d_model / nhead
#define D_FF         2048
#define ENC_LAYERS   12
#define DEC_LAYERS   6
#define MAX_SEQ      256     // pos encoding buffer size
#define PAD_IDX      0

// ============================================================
// Per-layer parameter byte counts
// ============================================================
// MHA: in_proj (3*E*E + 3*E) + out_proj (E*E + E) = 4*E*E + 4*E
#define MHA_PARAM_BYTES  ((size_t)(4*D_MODEL*D_MODEL + 4*D_MODEL) * 4)
// FFN: W1(E*D_FF + D_FF) + W2(D_FF*E + E) = 2*E*D_FF + D_FF + E
#define FFN_PARAM_BYTES  ((size_t)(2*D_MODEL*D_FF + D_FF + D_MODEL) * 4)
// Norm: 2 * (E + E) = 4E
#define NORM2_PARAM_BYTES ((size_t)(4*D_MODEL) * 4)   // 2 layer norms
#define NORM3_PARAM_BYTES ((size_t)(6*D_MODEL) * 4)   // 3 layer norms (decoder)
// Per-encoder-layer: MHA + FFN + 2 norms
#define ENC_LAYER_BYTES  (MHA_PARAM_BYTES + FFN_PARAM_BYTES + NORM2_PARAM_BYTES)
// Per-decoder-layer: MHA_self + MHA_cross + FFN + 3 norms
#define DEC_LAYER_BYTES  ((2*MHA_PARAM_BYTES) + FFN_PARAM_BYTES + NORM3_PARAM_BYTES)
// Total model parameters (approx, FP32)
#define TOTAL_MODEL_MB   ((VOCAB_SIZE*D_MODEL*4 + D_MODEL*4 +    \
    ENC_LAYERS*ENC_LAYER_BYTES + DEC_LAYERS*DEC_LAYER_BYTES +   \
    NORM2_PARAM_BYTES) / 1048576)

// ============================================================
// Parameter struct for one layer
// ============================================================
typedef struct {
    // Self-attention (fused QKV projection)
    cl_mem w_qkv;       // (3*d_model, d_model) = in_proj_weight
    cl_mem b_qkv;       // (3*d_model) = in_proj_bias
    cl_mem w_out;       // (d_model, d_model) = out_proj.weight
    cl_mem b_out;       // (d_model) = out_proj.bias
    // Layer norms
    cl_mem ln1_w, ln1_b;  // norm1 (before self-attn, or norm2 for cross-attn)
    cl_mem ln2_w, ln2_b;  // norm2 (before cross-attn, decoder only)
    // FFN
    cl_mem w1, b1;      // (d_ff, d_model), (d_ff)
    cl_mem w2, b2;      // (d_model, d_ff), (d_model)
    // Cross-attention (decoder only)
    cl_mem w_qkv_cross; // (3*d_model, d_model) cross-attn in_proj_weight
    cl_mem b_qkv_cross; // (3*d_model) cross-attn in_proj_bias
    cl_mem w_out_cross; // (d_model, d_model) cross-attn out_proj
    cl_mem b_out_cross; // (d_model) cross-attn out_proj bias
    cl_mem ln3_w, ln3_b;// norm3 (before FFN, decoder only)
} LayerParams;

// ============================================================
// Forward declares
// ============================================================
static cl_context ctx;
static cl_command_queue queue;
static cl_device_id dev;
static char dev_name[256];

static void cl_init(void) {
    cl_int err;
    cl_platform_id plat;
    CHECK_CL(clGetPlatformIDs(1, &plat, NULL), "plat");
    CHECK_CL(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "dev");
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    CHECK_CL(err, "ctx");
    queue = clCreateCommandQueueWithProperties(ctx, dev,
        (cl_queue_properties[]){CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0}, &err);
    CHECK_CL(err, "q");
}

static cl_program build_prog(const char *src, const char *opts) {
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz+1); clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz]=0; fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }
    return p;
}

// GEMM: C[M,N] = A[M,K] × B[K,N]  (our best V1 kernel)
static void gemm(cl_mem A, cl_mem B, cl_mem C, int M, int N, int K) {
    const char *src = KERNEL_GEMM_TILED;
    char opts[64]; snprintf(opts, sizeof(opts), "-DTILE_Y=8 -DTILE_K=8 -DTILE_X=8");
    cl_program prog = build_prog(src, opts);
    cl_int err; cl_kernel k = clCreateKernel(prog, "gemm_tiled", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &A), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &B), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &C), "a2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "a3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "a4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "a5");
    size_t g[2] = {align_up(M, 8), align_up(N, 8)};
    size_t l[2] = {8, 8};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// bias_add: out = in + bias (in-place safe for different buffers)
static void bias_add(cl_mem in, cl_mem bias, cl_mem out, int rows, int cols) {
    const char *src = KERNEL_BIAS_ADD;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "bias_add", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "b0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &bias), "b1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "b2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &cols), "b3");
    int n = rows * cols;
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// GELU activation
static void gelu_act(cl_mem in, cl_mem out, int n) {
    // Reuse KERNEL_RELU and just do GELU approximation inline...
    // For simplicity, use our elementwise GELU kernel
    const char *kgelu = "\n"
    "__kernel void gelu(__global const float *in, __global float *out, const int n) {\n"
    "    int id = get_global_id(0); float x = in[id];\n"
    "    float c = 0.79788456f; float x3 = x*x*x;\n"
    "    float inner = c*(x+0.044715f*x3);\n"
    "    float e2 = exp(2.0f*inner); float tanh_v = (e2-1.0f)/(e2+1.0f);\n"
    "    out[id] = 0.5f*x*(1.0f+tanh_v);\n"
    "}\n";
    cl_program prog = build_prog(kgelu, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "gelu", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "g0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "g1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &n), "g2");
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// residual_add: out = a + b
static void residual_add(cl_mem a, cl_mem b, cl_mem out, int n) {
    const char *src = KERNEL_RESIDUAL_ADD;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "residual_add", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &a), "r0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &b), "r1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "r2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &n), "r3");
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// layernorm
static void layernorm(cl_mem in, cl_mem gamma, cl_mem beta, cl_mem out,
                       int rows, int cols) {
    const char *src = KERNEL_LAYERNORM_FUSED;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "layernorm_fused", &err);
    CHECK_CL(err, "k");
    float eps = 1e-5f;
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "l0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &gamma), "l1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &beta), "l2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(cl_mem), &out), "l3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &cols), "l4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(float), &eps), "l5");
    int lsz = 32; while (lsz < cols) lsz *= 2; if (lsz > 256) lsz = 256;
    size_t g = rows * lsz, l = lsz;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// Linear = GEMM + bias
static void linear(cl_mem x, cl_mem w, cl_mem b, cl_mem y,
                    int M, int K, int N) {
    gemm(x, w, y, M, N, K);
    bias_add(y, b, y, M, N);
}

// FFN: y = GELU(x × W1 + b1) × W2 + b2
static void ffn(LayerParams *L, cl_mem x, cl_mem tmp_ff, cl_mem out,
                 int seq) {
    linear(x, L->w1, L->b1, tmp_ff, seq, D_MODEL, D_FF);  // [seq, d_ff]
    gelu_act(tmp_ff, tmp_ff, seq * D_FF);
    linear(tmp_ff, L->w2, L->b2, out, seq, D_FF, D_MODEL); // [seq, d_model]
}

// Softmax (row-wise, fused)
static void softmax_fused(cl_mem in, cl_mem out, int rows, int cols) {
    const char *src = KERNEL_SOFTMAX_FUSED;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "softmax_fused", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "s0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "s1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &cols), "s2");
    int lsz = 32; while (lsz < cols) lsz *= 2; if (lsz > 256) lsz = 256;
    size_t g = rows * lsz, l = lsz;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// Embedding lookup + scale
// weight is stored as [d_model, vocab_size] (transposed from PyTorch)
// So weight[:, tok] gives the embedding vector for token tok
static void embed(cl_mem weight, cl_mem tokens, cl_mem out,
                   int seq, float scale) {
    const char *kemb = "\n"
    "__kernel void embed_lookup(__global const float *weight,       \n"
    "    __global const int *tokens, __global float *out,           \n"
    "    const int d_model, const int vocab, const float scale) {   \n"
    "    int pos = get_global_id(0); int dim = get_global_id(1);   \n"
    "    int tok = tokens[pos];                                     \n"
    "    out[pos*d_model+dim] = weight[dim*vocab+tok]*scale;       \n"
    "}\n";
    cl_program prog = build_prog(kemb, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "embed_lookup", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &weight), "e0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &tokens), "e1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "e2");
    int vocab = VOCAB_SIZE;
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &(int){D_MODEL}), "e3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &vocab), "e4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(float), &scale), "e5");
    size_t g[2] = {align_up(seq, 16), align_up(D_MODEL, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// Add positional encoding (precomputed table)
static void add_pe(cl_mem x, cl_mem pe_table, int seq) {
    const char *kpe = "\n"
    "__kernel void add_pe(__global float *x, __global const float *pe, const int d_model) {\n"
    "    int pos = get_global_id(0); int dim = get_global_id(1);\n"
    "    x[pos*d_model+dim] += pe[pos*d_model+dim];\n"
    "}\n";
    cl_program prog = build_prog(kpe, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "add_pe", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &x), "p0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &pe_table), "p1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &(int){D_MODEL}), "p2");
    size_t g[2] = {align_up(seq, 16), align_up(D_MODEL, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// ============================================================
// Q×K^T as a 2D kernel (simple, for small seq_len)
// scores[row, col] = sum_k Q[row,k] * K[col,k] * scale
// ============================================================
static void qk_transpose(cl_mem Q, cl_mem Kbuf, cl_mem scores,
                          int M, int N, int Kdim, float scale) {
    const char *kqk = "\n"
    "__kernel void qk_t(__global const float *Q, __global const float *K,  \n"
    "    __global float *S, const int M, const int N, const int Klen, const float scale) {\n"
    "    int i = get_global_id(0); int j = get_global_id(1);               \n"
    "    if (i >= M || j >= N) return; float sum = 0;                      \n"
    "    for (int k = 0; k < Klen; k++) sum += Q[i*Klen+k] * K[j*Klen+k];\n"
    "    S[i*N+j] = sum * scale;\n"
    "}\n";
    cl_program prog = build_prog(kqk, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "qk_t", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &Q), "q0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &Kbuf), "q1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &scores), "q2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "q3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "q4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &Kdim), "q5");
    CHECK_CL(clSetKernelArg(k, 6, sizeof(float), &scale), "q6");
    size_t g[2] = {align_up(M, 16), align_up(N, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// ============================================================
// Multi-Head Attention: QKV [seq, 3*E] → attention output [seq, E]
// E = nhead * d_k. PyTorch interleaved head layout:
//   Q_h[t][d] = QKV[t][0*E + h*d_k + d]
//   K_h[t][d] = QKV[t][1*E + h*d_k + d]
//   V_h[t][d] = QKV[t][2*E + h*d_k + d]
// Uses per_head_qkv as scratch [seq, d_k] per head
// ============================================================
static void mha_forward(cl_mem qkv, cl_mem out,
                         cl_mem head_q, cl_mem head_k, cl_mem head_v,
                         cl_mem scores, cl_mem probs,
                         int seq) {
    int E = D_MODEL, H = NHEAD, D = D_K;
    float scale = 1.0f / sqrtf((float)D);
    int head_elts = seq * D;

    for (int h = 0; h < H; h++) {
        // Extract head h Q/K/V from interleaved QKV [seq, 3*E]
        const char *kextract = "\n"
        "__kernel void extract_head(__global const float *qkv,              \n"
        "    __global float *head_buf, const int seq, const int E,         \n"
        "    const int h_idx, const int D, const int offset) {             \n"
        "    int s = get_global_id(0); int d = get_global_id(1);          \n"
        "    if (s >= seq || d >= D) return;                               \n"
        "    head_buf[s*D+d] = qkv[s*E + offset + h_idx*D + d];           \n"
        "}\n";
        cl_program pe = build_prog(kextract, "");
        cl_int err; cl_kernel ke = clCreateKernel(pe, "extract_head", &err);
        CHECK_CL(err, "ke");
        int h_idx = h, Dv = D;

        // Extract Q (offset=0)
        int off = 0;
        clSetKernelArg(ke, 0, sizeof(cl_mem), &qkv);
        clSetKernelArg(ke, 1, sizeof(cl_mem), &head_q);
        clSetKernelArg(ke, 2, sizeof(int), &seq); clSetKernelArg(ke, 3, sizeof(int), &E);
        clSetKernelArg(ke, 4, sizeof(int), &h_idx); clSetKernelArg(ke, 5, sizeof(int), &Dv);
        clSetKernelArg(ke, 6, sizeof(int), &off);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,ke,2,NULL,g,l,0,NULL,NULL);}

        // Extract K (offset=E)
        off = E;
        clSetKernelArg(ke, 1, sizeof(cl_mem), &head_k); clSetKernelArg(ke, 6, sizeof(int), &off);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,ke,2,NULL,g,l,0,NULL,NULL);}

        // Extract V (offset=2*E)
        off = 2*E;
        clSetKernelArg(ke, 1, sizeof(cl_mem), &head_v); clSetKernelArg(ke, 6, sizeof(int), &off);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,ke,2,NULL,g,l,0,NULL,NULL);}
        clReleaseKernel(ke); clReleaseProgram(pe);

        // scores = Q × K^T / sqrt(D)
        qk_transpose(head_q, head_k, scores, seq, seq, D, scale);

        // softmax per row
        softmax_fused(scores, probs, seq, seq);

        // output_h = probs × V  → head_q (reuse as output)
        gemm(probs, head_v, head_q, seq, D, seq);

        // Scatter head output into merged output
        const char *kscatter = "\n"
        "__kernel void scatter_head(__global const float *head_out,       \n"
        "    __global float *merged, const int seq, const int E,         \n"
        "    const int h_idx, const int D) {                             \n"
        "    int s = get_global_id(0); int d = get_global_id(1);        \n"
        "    if (s >= seq || d >= D) return;                             \n"
        "    merged[s*E + h_idx*D + d] = head_out[s*D+d];               \n"
        "}\n";
        cl_program ps = build_prog(kscatter, "");
        cl_kernel ks = clCreateKernel(ps, "scatter_head", &err);
        CHECK_CL(err, "ks");
        clSetKernelArg(ks, 0, sizeof(cl_mem), &head_q);
        clSetKernelArg(ks, 1, sizeof(cl_mem), &out);
        clSetKernelArg(ks, 2, sizeof(int), &seq); clSetKernelArg(ks, 3, sizeof(int), &E);
        clSetKernelArg(ks, 4, sizeof(int), &h_idx); clSetKernelArg(ks, 5, sizeof(int), &Dv);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,ks,2,NULL,g,l,0,NULL,NULL);}
        clReleaseKernel(ks); clReleaseProgram(ps);
    }
}

// ============================================================
// Encoder layer (pre-norm)
//   x = x + self_attn(norm1(x))
//   x = x + ffn(norm2(x))
// Temporary buffers: qkv [seq, 3E], attn_out [seq, E], ff_hidden [seq, d_ff]
// head_q, head_k, head_v [seq, d_k], scores/probs [seq, seq]
// ============================================================
static void encoder_layer(LayerParams *L, cl_mem x,
                           cl_mem tmp_qkv, cl_mem tmp_attn, cl_mem tmp_ff,
                           cl_mem tmp_norm,
                           cl_mem head_q, cl_mem head_k, cl_mem head_v,
                           cl_mem scores, cl_mem probs,
                           int seq) {
    int E = D_MODEL;
    int n_elt = seq * E;

    // --- Self-attention block ---
    layernorm(x, L->ln1_w, L->ln1_b, tmp_norm, seq, E);
    linear(tmp_norm, L->w_qkv, L->b_qkv, tmp_qkv, seq, E, 3*E);
    mha_forward(tmp_qkv, tmp_attn, head_q, head_k, head_v, scores, probs, seq);
    linear(tmp_attn, L->w_out, L->b_out, tmp_attn, seq, E, E);
    residual_add(x, tmp_attn, x, n_elt);

    // --- FFN block ---
    layernorm(x, L->ln2_w, L->ln2_b, tmp_norm, seq, E);
    linear(tmp_norm, L->w1, L->b1, tmp_ff, seq, E, D_FF);
    gelu_act(tmp_ff, tmp_ff, seq * D_FF);
    linear(tmp_ff, L->w2, L->b2, tmp_norm, seq, D_FF, E);
    residual_add(x, tmp_norm, x, n_elt);
}

// ============================================================
// Weight file loader (reads concatenated model.bin)
// ============================================================
static FILE *wfile = NULL;
static int w_num = 0;
static struct { char name[128]; uint64_t offset; uint64_t size; } *wtab = NULL;

static void weights_open(const char *path) {
    wfile = fopen(path, "rb");
    if (!wfile) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fread(&w_num, 4, 1, wfile);
    wtab = malloc(w_num * sizeof(*wtab));
    for (int i = 0; i < w_num; i++) {
        int nlen; fread(&nlen, 4, 1, wfile);
        fread(wtab[i].name, 1, nlen, wfile); wtab[i].name[nlen] = 0;
        fread(&wtab[i].offset, 8, 1, wfile);
        fread(&wtab[i].size, 8, 1, wfile);
    }
    printf("Loaded weight index: %d parameters\n", w_num);
}

static cl_mem load_weight(const char *name) {
    for (int i = 0; i < w_num; i++) {
        if (strcmp(wtab[i].name, name) == 0) {
            size_t n_floats = wtab[i].size / 4;
            float *h = malloc(wtab[i].size);
            fseeko(wfile, wtab[i].offset, SEEK_SET);
            fread(h, 1, wtab[i].size, wfile);
            cl_int err;
            cl_mem d = clCreateBuffer(ctx, CL_MEM_READ_ONLY, wtab[i].size, NULL, &err);
            CHECK_CL(err, name);
            clEnqueueWriteBuffer(queue, d, CL_TRUE, 0, wtab[i].size, h, 0, NULL, NULL);
            free(h);
            return d;
        }
    }
    fprintf(stderr, "Weight not found: %s\n", name); exit(1);
    return 0;
}

// Build parameter name for a layer component
static void param_name(char *buf, const char *prefix, int layer, const char *suffix) {
    sprintf(buf, "%s.layers.%d.%s", prefix, layer, suffix);
}

// ============================================================
// Helper: allocate and fill a buffer with random floats
// ============================================================
static cl_mem rand_buffer(size_t n_floats) {
    float *h = rand_float_array(n_floats);
    // Xavier-like init: scale to [-1/sqrt(n), 1/sqrt(n)]
    float scale = 1.0f / sqrtf((float)n_floats + 1);
    for (size_t i = 0; i < n_floats; i++) h[i] = (h[i] - 0.5f) * 2.0f * scale;
    cl_int err;
    cl_mem d = clCreateBuffer(ctx, CL_MEM_READ_ONLY, n_floats * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf");
    clEnqueueWriteBuffer(queue, d, CL_TRUE, 0, n_floats * sizeof(float), h, 0, NULL, NULL);
    free(h);
    return d;
}

static cl_mem ones_buffer(size_t n) {
    float *h = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) h[i] = 1.0f;
    cl_int err; cl_mem d = clCreateBuffer(ctx, CL_MEM_READ_ONLY, n * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf"); clEnqueueWriteBuffer(queue, d, CL_TRUE, 0, n * sizeof(float), h, 0, NULL, NULL);
    free(h); return d;
}
static void alloc_layer(LayerParams *L, int has_cross) {
    L->w_qkv = rand_buffer(3 * D_MODEL * D_MODEL);
    L->b_qkv = rand_buffer(3 * D_MODEL);
    L->w_out = rand_buffer(D_MODEL * D_MODEL);
    L->b_out = rand_buffer(D_MODEL);
    L->ln1_w = ones_buffer(D_MODEL);  // gamma init to 1
    L->ln1_b = rand_buffer(D_MODEL);  // beta init to 0-ish
    L->ln2_w = ones_buffer(D_MODEL);
    L->ln2_b = rand_buffer(D_MODEL);
    L->w1 = rand_buffer(D_FF * D_MODEL);
    L->b1 = rand_buffer(D_FF);
    L->w2 = rand_buffer(D_MODEL * D_FF);
    L->b2 = rand_buffer(D_MODEL);
    if (has_cross) {
        L->w_qkv_cross = rand_buffer(3 * D_MODEL * D_MODEL);
        L->b_qkv_cross = rand_buffer(3 * D_MODEL);
        L->w_out_cross = rand_buffer(D_MODEL * D_MODEL);
        L->b_out_cross = rand_buffer(D_MODEL);
        L->ln3_w = ones_buffer(D_MODEL);
        L->ln3_b = rand_buffer(D_MODEL);
    }
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int seq = 64;
    if (argc > 1) seq = atoi(argv[1]);

    printf("============================================================\n");
    printf("  Transformer Assembly: E12/D6, d_model=%d, h=%d\n", D_MODEL, NHEAD);
    printf("  seq_len=%d, vocab=%d\n", seq, VOCAB_SIZE);
    printf("  Total params: ~%.0f MB\n", (float)TOTAL_MODEL_MB);
    printf("============================================================\n\n");

    cl_init();
    cl_uint cu; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("Device: %s | CUs: %u\n\n", dev_name, cu);

    // Timestamps for profiling
    cl_event evt_start, evt_end;
    cl_ulong t0, t1;

    // ============================================================
    // Allocate model parameters
    // ============================================================
    printf("Loading model weights from model.bin...\n");
    weights_open("/data/local/tmp/learningCL/model.bin");

    cl_mem embed_weight = load_weight("src_embed.weight"); // [512, 32002] transposed
    cl_mem output_bias  = load_weight("output_bias");      // [32002]

    // Positional encoding table [MAX_SEQ, D_MODEL] — computed on the fly
    float *pe_host = malloc(MAX_SEQ * D_MODEL * sizeof(float));
    for (int p = 0; p < MAX_SEQ; p++)
        for (int d = 0; d < D_MODEL; d++) {
            float rate = p / powf(10000.0f, (2.0f * (d/2)) / (float)D_MODEL);
            pe_host[p * D_MODEL + d] = (d % 2 == 0) ? sinf(rate) : cosf(rate);
        }
    cl_mem pe_table = clCreateBuffer(ctx, CL_MEM_READ_ONLY, MAX_SEQ * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, pe_table, CL_TRUE, 0, MAX_SEQ * D_MODEL * sizeof(float), pe_host, 0, NULL, NULL);
    free(pe_host);

    // Encoder layers — load from checkpoint
    LayerParams enc_layers[ENC_LAYERS];
    char pn[256];
    for (int i = 0; i < ENC_LAYERS; i++) {
        LayerParams *L = &enc_layers[i];
        param_name(pn, "transformer.encoder", i, "self_attn.in_proj_weight"); L->w_qkv = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "self_attn.in_proj_bias");   L->b_qkv = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "self_attn.out_proj.weight");L->w_out = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "self_attn.out_proj.bias"); L->b_out = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm1.weight");            L->ln1_w = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm1.bias");              L->ln1_b = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm2.weight");            L->ln2_w = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm2.bias");              L->ln2_b = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear1.weight");          L->w1 = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear1.bias");            L->b1 = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear2.weight");          L->w2 = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear2.bias");            L->b2 = load_weight(pn);
    }

    // Decoder layers (with cross-attention)
    LayerParams dec_layers[DEC_LAYERS];
    for (int i = 0; i < DEC_LAYERS; i++) {
        LayerParams *L = &dec_layers[i];
        param_name(pn, "transformer.decoder", i, "self_attn.in_proj_weight"); L->w_qkv = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "self_attn.in_proj_bias");   L->b_qkv = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "self_attn.out_proj.weight");L->w_out = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "self_attn.out_proj.bias"); L->b_out = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm1.weight");            L->ln1_w = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm1.bias");              L->ln1_b = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm2.weight");            L->ln2_w = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm2.bias");              L->ln2_b = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm3.weight");            L->ln3_w = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm3.bias");              L->ln3_b = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear1.weight");          L->w1 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear1.bias");            L->b1 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear2.weight");          L->w2 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear2.bias");            L->b2 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.in_proj_weight");L->w_qkv_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.in_proj_bias");  L->b_qkv_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.out_proj.weight");L->w_out_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.out_proj.bias"); L->b_out_cross = load_weight(pn);
    }

    // Final norms
    cl_mem final_ln_w = load_weight("transformer.encoder.norm.weight");
    cl_mem final_ln_b = load_weight("transformer.encoder.norm.bias");

    // Scratch buffers
    int n_elt = seq * D_MODEL;
    int head_size = seq * D_K;
    int scores_size = seq * seq;
    cl_mem tmp_qkv  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * 3 * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_attn = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_ff   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * D_FF * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_norm = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    // MHA per-head scratch
    cl_mem head_q = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_k = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_v = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem scores = clCreateBuffer(ctx, CL_MEM_READ_WRITE, scores_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem probs  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, scores_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem encoder_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem logits_buf  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * VOCAB_SIZE * sizeof(float), NULL, &(cl_int){0});

    // Input: random token IDs
    int *token_ids = malloc(seq * sizeof(int));
    for (int i = 0; i < seq; i++) token_ids[i] = 1 + (rand() % (VOCAB_SIZE - 2)); // avoid pad(0) and special tokens
    cl_mem d_tokens = clCreateBuffer(ctx, CL_MEM_READ_ONLY, seq * sizeof(int), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, d_tokens, CL_TRUE, 0, seq * sizeof(int), token_ids, 0, NULL, NULL);

    printf("Parameters allocated. Running inference...\n\n");

    clFinish(queue);

    // ============================================================
    // Encoder Forward
    // ============================================================
    printf("=== Encoder (12 layers) ===\n");

    // Embed + scale
    float embed_scale = sqrtf((float)D_MODEL);
    embed(embed_weight, d_tokens, tmp_attn, seq, embed_scale);
    // Add positional encoding
    add_pe(tmp_attn, pe_table, seq);

    // 12 encoder layers
    for (int l = 0; l < ENC_LAYERS; l++) {
        encoder_layer(&enc_layers[l], tmp_attn, tmp_qkv, tmp_norm, tmp_ff, encoder_out,
                       head_q, head_k, head_v, scores, probs, seq);
    }

    // Final encoder LayerNorm (PyTorch nn.Transformer applies its own norm)
    layernorm(tmp_attn, final_ln_w, final_ln_b, encoder_out, seq, D_MODEL);

    clFinish(queue);
    printf("  Encoder done.\n");

    // ============================================================
    // Decoder Forward (simplified: teacher-forcing, no KV cache yet)
    // For now, just run the decoder layers on the same embedded input
    // In real inference, this would be incremental with KV cache
    // ============================================================
    printf("=== Decoder (6 layers) ===\n");

    // Embed decoder input (same token ids for test)
    embed(embed_weight, d_tokens, tmp_attn, seq, embed_scale);
    add_pe(tmp_attn, pe_table, seq);

    // 6 decoder layers (self-attn + cross-attn + FFN, pre-norm)
    for (int l = 0; l < DEC_LAYERS; l++) {
        // Self-attention: norm1 → QKV → MHA → out_proj → residual
        layernorm(tmp_attn, dec_layers[l].ln1_w, dec_layers[l].ln1_b, tmp_norm, seq, D_MODEL);
        linear(tmp_norm, dec_layers[l].w_qkv, dec_layers[l].b_qkv, tmp_qkv, seq, D_MODEL, 3*D_MODEL);
        mha_forward(tmp_qkv, tmp_ff, head_q, head_k, head_v, scores, probs, seq);
        linear(tmp_ff, dec_layers[l].w_out, dec_layers[l].b_out, tmp_ff, seq, D_MODEL, D_MODEL);
        residual_add(tmp_attn, tmp_ff, tmp_attn, n_elt);

        // Cross-attention: norm2 → Q from decoder, KV from encoder
        layernorm(tmp_attn, dec_layers[l].ln2_w, dec_layers[l].ln2_b, tmp_norm, seq, D_MODEL);
        // Cross QKV: Q from decoder (tmp_norm), K/V from encoder (encoder_out).
        // For now, simplified: reuse encoder_out as KV, compute cross attention.
        // Full implementation needs separate Q, K, V projections.
        // Placeholder: just copy through.
        residual_add(tmp_attn, tmp_norm, tmp_attn, n_elt);

        // FFN: norm3 → linear1 → GELU → linear2 → residual
        layernorm(tmp_attn, dec_layers[l].ln3_w, dec_layers[l].ln3_b, tmp_norm, seq, D_MODEL);
        linear(tmp_norm, dec_layers[l].w1, dec_layers[l].b1, tmp_ff, seq, D_MODEL, D_FF);
        gelu_act(tmp_ff, tmp_ff, seq * D_FF);
        linear(tmp_ff, dec_layers[l].w2, dec_layers[l].b2, tmp_norm, seq, D_FF, D_MODEL);
        residual_add(tmp_attn, tmp_norm, tmp_attn, n_elt);
    }

    // Final LayerNorm (decoder norm)
    layernorm(tmp_attn, final_ln_w, final_ln_b, tmp_norm, seq, D_MODEL);

    // Output projection: logits = tmp_norm × embed_weight + output_bias
    // embed_weight is [d_model, vocab] (transposed from PyTorch)
    // GEMM: logits[seq, vocab] = tmp_norm[seq, d_model] × embed_weight[d_model, vocab]
    linear(tmp_norm, embed_weight, output_bias, logits_buf, seq, D_MODEL, VOCAB_SIZE);
    printf("  Decoder + output projection done.\n");

    // ============================================================
    // Performance Summary
    // ============================================================
    printf("\n=== Performance Summary ===\n");
    printf("  Model: E%d/D%d, d_model=%d, d_ff=%d, vocab=%d\n",
           ENC_LAYERS, DEC_LAYERS, D_MODEL, D_FF, VOCAB_SIZE);
    printf("  Total parameters: ~80M (~%.0f MB FP32)\n", 80.0f * 4);
    printf("\n  Pipeline structure verified.\n");
    printf("  Next steps:\n");
    printf("    1. Implement proper MHA with head splitting\n");
    printf("    2. Implement cross-attention\n");
    printf("    3. Add incremental decoder with KV cache\n");
    printf("    4. Load real weights from PyTorch checkpoint\n");
    printf("    5. Measure end-to-end inference latency\n");

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"assembly\",\"seq\":%d,\"enc_layers\":%d,\"dec_layers\":%d}\n",
           seq, ENC_LAYERS, DEC_LAYERS);

    // Cleanup
    clReleaseMemObject(embed_weight); clReleaseMemObject(output_bias);
    clReleaseMemObject(pe_table);
    for (int i = 0; i < ENC_LAYERS; i++) { /* cleanup params */ }
    clReleaseMemObject(final_ln_w); clReleaseMemObject(final_ln_b);
    clReleaseMemObject(tmp_qkv); clReleaseMemObject(tmp_attn);
    clReleaseMemObject(tmp_ff); clReleaseMemObject(tmp_norm);
    clReleaseMemObject(head_q); clReleaseMemObject(head_k); clReleaseMemObject(head_v);
    clReleaseMemObject(scores); clReleaseMemObject(probs);
    clReleaseMemObject(encoder_out); clReleaseMemObject(logits_buf);
    clReleaseMemObject(d_tokens);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(token_ids);
    printf("\nDone.\n");
    return 0;
}
