// Shared OpenCL kernels for Transformer components (Phase 2+)
// Include this header to get the core GEMM kernel used by all layers.
#ifndef TRANSFORM_KERNELS_H
#define TRANSFORM_KERNELS_H

// ============================================================
// Tiled GEMM — our best general-purpose matrix multiply
// C[M,N] = A[M,K] × B[K,N]
// Uses local memory tiling. TILE size set at compile time.
// ============================================================
#define KERNEL_GEMM_TILED \
"__kernel void gemm_tiled(__global const float *A,                 \n" \
"                         __global const float *B,                 \n" \
"                         __global float *C,                       \n" \
"                         const int M, const int N, const int K) { \n" \
"    int row = get_global_id(0);                                   \n" \
"    int col = get_global_id(1);                                   \n" \
"    if (row >= M || col >= N) return;                             \n" \
"                                                                  \n" \
"    __local float tileA[TILE_Y][TILE_K];                          \n" \
"    __local float tileB[TILE_K][TILE_X];                          \n" \
"                                                                  \n" \
"    int localRow = get_local_id(0);                               \n" \
"    int localCol = get_local_id(1);                               \n" \
"                                                                  \n" \
"    float sum = 0.0f;                                             \n" \
"    int numTiles = (K + TILE_K - 1) / TILE_K;                     \n" \
"                                                                  \n" \
"    for (int t = 0; t < numTiles; t++) {                          \n" \
"        int kBase = t * TILE_K;                                   \n" \
"        int kOffA = kBase + localCol;                              \n" \
"        int kOffB = kBase + localRow;                              \n" \
"                                                                  \n" \
"        tileA[localRow][localCol] =                               \n" \
"            (row < M && kOffA < K) ? A[row * K + kOffA] : 0.0f; \n" \
"                                                                  \n" \
"        tileB[localRow][localCol] =                               \n" \
"            (kOffB < K && col < N) ? B[kOffB * N + col] : 0.0f; \n" \
"                                                                  \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n" \
"                                                                  \n" \
"        for (int k = 0; k < TILE_K; k++)                          \n" \
"            sum += tileA[localRow][k] * tileB[k][localCol];      \n" \
"                                                                  \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n" \
"    }                                                             \n" \
"    C[row * N + col] = sum;                                       \n" \
"}                                                                 \n"

// ============================================================
// bias_add: out[i] = in[i] + bias[i % cols]
// ============================================================
#define KERNEL_BIAS_ADD \
"__kernel void bias_add(__global const float *in,                  \n" \
"                       __global const float *bias,                \n" \
"                       __global float *out,                       \n" \
"                       const int cols) {                          \n" \
"    int id = get_global_id(0);                                    \n" \
"    out[id] = in[id] + bias[id % cols];                           \n" \
"}                                                                 \n"

// ============================================================
// relu
// ============================================================
#define KERNEL_RELU \
"__kernel void relu(__global const float *in,                      \n" \
"                   __global float *out,                           \n" \
"                   const int n) {                                 \n" \
"    int id = get_global_id(0);                                    \n" \
"    out[id] = fmax(in[id], 0.0f);                                \n" \
"}                                                                 \n"

// ============================================================
// residual_add: out = a + b
// ============================================================
#define KERNEL_RESIDUAL_ADD \
"__kernel void residual_add(__global const float *a,               \n" \
"                           __global const float *b,               \n" \
"                           __global float *out,                   \n" \
"                           const int n) {                         \n" \
"    int id = get_global_id(0);                                    \n" \
"    out[id] = a[id] + b[id];                                      \n" \
"}                                                                 \n"

// ============================================================
// Fused softmax (one workgroup per row, local reduction)
// Each thread handles cols/lsz elements, supporting cols up to 1024.
// ============================================================
#define KERNEL_SOFTMAX_FUSED \
"__kernel void softmax_fused(__global const float *in,             \n" \
"                            __global float *out,                  \n" \
"                            const int cols) {                     \n" \
"    int row = get_group_id(0);                                    \n" \
"    int lid = get_local_id(0);                                    \n" \
"    int lsz = get_local_size(0);                                  \n" \
"                                                                  \n" \
"    __local float scratch[256];                                   \n" \
"                                                                  \n" \
"    /* Stage 1: find row max (each thread does cols/lsz elems) */ \n" \
"    float local_max = -INFINITY;                                  \n" \
"    for (int c = lid; c < cols; c += lsz) {                       \n" \
"        float v = in[row * cols + c];                             \n" \
"        if (v > local_max) local_max = v;                         \n" \
"    }                                                             \n" \
"    scratch[lid] = local_max;                                     \n" \
"    barrier(CLK_LOCAL_MEM_FENCE);                                 \n" \
"                                                                  \n" \
"    for (int s = lsz / 2; s > 0; s >>= 1) {                       \n" \
"        if (lid < s && lid + s < lsz && scratch[lid + s] > scratch[lid]) \n" \
"            scratch[lid] = scratch[lid + s];                      \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n" \
"    }                                                             \n" \
"    float row_max = scratch[0];                                   \n" \
"                                                                  \n" \
"    /* Stage 2: compute exp and sum */                             \n" \
"    float local_sum = 0.0f;                                       \n" \
"    for (int c = lid; c < cols; c += lsz) {                       \n" \
"        float ev = exp(in[row * cols + c] - row_max);            \n" \
"        local_sum += ev;                                          \n" \
"    }                                                             \n" \
"    scratch[lid] = local_sum;                                     \n" \
"    barrier(CLK_LOCAL_MEM_FENCE);                                 \n" \
"                                                                  \n" \
"    for (int s = lsz / 2; s > 0; s >>= 1) {                       \n" \
"        if (lid < s && lid + s < lsz)                             \n" \
"            scratch[lid] += scratch[lid + s];                     \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                             \n" \
"    }                                                             \n" \
"    float row_sum = scratch[0];                                   \n" \
"                                                                  \n" \
"    /* Stage 3: normalize and write (multiple elems per thread) */ \n" \
"    for (int c = lid; c < cols; c += lsz)                         \n" \
"        out[row * cols + c] = exp(in[row * cols + c] - row_max) / row_sum;\n" \
"}                                                                 \n"

// ============================================================
// Fused LayerNorm (one workgroup per row, local reduction)
// Each thread handles cols/lsz elements, supports cols up to 1024.
// ============================================================
#define KERNEL_LAYERNORM_FUSED \
"__kernel void layernorm_fused(__global const float *in,           \n" \
"                              __global const float *gamma,        \n" \
"                              __global const float *beta,          \n" \
"                              __global float *out,                 \n" \
"                              const int cols,                      \n" \
"                              const float eps) {                   \n" \
"    int row = get_group_id(0);                                     \n" \
"    int lid = get_local_id(0);                                     \n" \
"    int lsz = get_local_size(0);                                   \n" \
"                                                                   \n" \
"    __local float scratch[256];                                    \n" \
"                                                                   \n" \
"    /* Stage 1: compute sum (for mean) */                          \n" \
"    float local_sum = 0.0f;                                        \n" \
"    for (int c = lid; c < cols; c += lsz)                          \n" \
"        local_sum += in[row * cols + c];                          \n" \
"    scratch[lid] = local_sum;                                      \n" \
"    barrier(CLK_LOCAL_MEM_FENCE);                                  \n" \
"                                                                   \n" \
"    for (int s = lsz / 2; s > 0; s >>= 1) {                        \n" \
"        if (lid < s && lid + s < lsz)                              \n" \
"            scratch[lid] += scratch[lid + s];                      \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                              \n" \
"    }                                                              \n" \
"    float mean = scratch[0] / (float)cols;                        \n" \
"                                                                   \n" \
"    /* Stage 2: compute variance */                                \n" \
"    float local_var = 0.0f;                                        \n" \
"    for (int c = lid; c < cols; c += lsz) {                        \n" \
"        float diff = in[row * cols + c] - mean;                   \n" \
"        local_var += diff * diff;                                  \n" \
"    }                                                              \n" \
"    scratch[lid] = local_var;                                      \n" \
"    barrier(CLK_LOCAL_MEM_FENCE);                                  \n" \
"                                                                   \n" \
"    for (int s = lsz / 2; s > 0; s >>= 1) {                        \n" \
"        if (lid < s && lid + s < lsz)                              \n" \
"            scratch[lid] += scratch[lid + s];                      \n" \
"        barrier(CLK_LOCAL_MEM_FENCE);                              \n" \
"    }                                                              \n" \
"    float var = scratch[0] / (float)cols;                         \n" \
"                                                                   \n" \
"    /* Stage 3: normalize + scale + shift */                       \n" \
"    float inv_std = 1.0f / sqrt(var + eps);                       \n" \
"    for (int c = lid; c < cols; c += lsz) {                        \n" \
"        float x = (in[row * cols + c] - mean) * inv_std;         \n" \
"        out[row * cols + c] = x * gamma[c] + beta[c];            \n" \
"    }                                                              \n" \
"}                                                                  \n"

#endif
