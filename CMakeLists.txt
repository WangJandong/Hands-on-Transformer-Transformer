cmake_minimum_required(VERSION 3.10)
project(opencl_infer C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Target OpenCL 3.0 (matches device support)
add_definitions(-DCL_TARGET_OPENCL_VERSION=300)

# Include and library paths (all inside project)
include_directories(${CMAKE_SOURCE_DIR}/include)
link_directories(${CMAKE_SOURCE_DIR}/lib)

# ---- Targets ----
add_executable(vec_add src/vec_add.c)
target_link_libraries(vec_add OpenCL)

add_executable(01_local_memory src/01_local_memory.c)
target_link_libraries(01_local_memory OpenCL)

add_executable(02_pipeline src/02_pipeline.c)
target_link_libraries(02_pipeline OpenCL)

add_executable(03_tuning src/03_tuning.c)
target_link_libraries(03_tuning OpenCL)

add_executable(04_int8_vs_fp16 src/04_int8_vs_fp16.c)
target_link_libraries(04_int8_vs_fp16 OpenCL)

# ---- Transformer step-by-step ----
# Phase 1: Core primitives
add_executable(t01_gemm       src/transformer/01_gemm.c)
add_executable(t02_elewise    src/transformer/02_elementwise.c)
add_executable(t03_softmax    src/transformer/03_softmax.c)
add_executable(t04_layernorm  src/transformer/04_layernorm.c)
# Phase 2: Layer components
add_executable(t05_linear     src/transformer/05_linear.c)
add_executable(t06_attention  src/transformer/06_attention.c)
add_executable(t07_mha        src/transformer/07_mha.c)
add_executable(t08_ffn        src/transformer/08_ffn.c)
# Phase 2b: Additional basic modules
add_executable(t09_gemm_nt    src/transformer/09_gemm_nt.c)
add_executable(t10_transpose  src/transformer/10_transpose.c)
add_executable(t11_embedding  src/transformer/11_embedding.c)
add_executable(t12_mask_ops   src/transformer/12_mask_ops.c)
# Phase 2c: GEMM optimization deep-dive
add_executable(t13_gemm_opt   src/transformer/13_gemm_opt.c)
add_executable(t14_precision  src/transformer/14_precision.c)
add_executable(t15_gemm_v2    src/transformer/15_gemm_v2.c)
add_executable(t16_assembly   src/transformer/16_assembly.c)
add_executable(t17_kv_cache   src/transformer/17_kv_cache.c)
add_executable(t18_optimize   src/transformer/18_optimize.c)
# Phase 3: Assembly (KV cache added)
# Phase 4: Optimizations
# Phase 4: Optimizations (coming next)

set(TRANSFORMER_TARGETS
    t01_gemm t02_elewise t03_softmax t04_layernorm
    t05_linear t06_attention t07_mha t08_ffn
    t09_gemm_nt t10_transpose t11_embedding t12_mask_ops
    t13_gemm_opt t14_precision t15_gemm_v2 t16_assembly t17_kv_cache t18_optimize)

foreach(tgt ${TRANSFORMER_TARGETS})
    target_link_libraries(${tgt} OpenCL)
endforeach()
