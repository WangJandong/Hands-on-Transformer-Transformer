// Transformer model configuration and shared utilities
// "Attention Is All You Need" — base model dimensions
#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include "compat.h"

// ============================================================
// Model dimensions (Transformer base, ~65M params)
// ============================================================
#define T_D_MODEL     512
#define T_D_FF        2048
#define T_NUM_HEADS   8
#define T_NUM_LAYERS  6
#define T_D_K         64    // d_model / num_heads
#define T_D_V         64

// ============================================================
// Per-layer parameter counts (in floats)
// ============================================================
// MHA: Q_weight + Q_bias + K_weight + K_bias + V_weight + V_bias + O_weight + O_bias
//    = 4 * (d_model * d_model + d_model)
#define T_MHA_PARAMS   (4 * (T_D_MODEL * T_D_MODEL + T_D_MODEL))
// 前馈网络: W1 + b1 + W2 + b2 = d_model*d_ff + d_ff + d_ff*d_model + d_model
#define T_FFN_PARAMS   (T_D_MODEL * T_D_FF + T_D_FF + T_D_FF * T_D_MODEL + T_D_MODEL)
// LayerNorm x2: each has gamma + beta = 2 * d_model
#define T_NORM_PARAMS   (4 * T_D_MODEL)
// Per layer total
#define T_LAYER_PARAMS  (T_MHA_PARAMS + T_FFN_PARAMS + T_NORM_PARAMS)
// Embedding: vocab_size * d_model (shared for input/output typically)
// Total model params (6 layers, excluding embedding)

// ============================================================
// Utility: aligned size for workgroup
// ============================================================
static inline size_t align_up(size_t n, size_t multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

// ============================================================
// Utility: allocate random float array
// ============================================================
static inline float *rand_float_array(size_t n) {
    float *a = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) a[i] = (float)rand() / (float)RAND_MAX;
    return a;
}

// ============================================================
// Utility: compare two float arrays, return max absolute error
// ============================================================
static inline float compare_arrays(const float *a, const float *b, int n,
                                    float *max_err, int *err_count) {
    float max_e = 0.0f;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        float e = fabsf(a[i] - b[i]);
        if (e > max_e) max_e = e;
        if (e > 1e-3f) cnt++;  // 1e-3 tolerance for FP32
    }
    if (max_err) *max_err = max_e;
    if (err_count) *err_count = cnt;
    return max_e;
}

#endif
