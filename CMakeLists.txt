cmake_minimum_required(VERSION 3.10)
project(opencl_infer C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Target OpenCL 3.0 (matches device support)
add_definitions(-DCL_TARGET_OPENCL_VERSION=300)

# Include and library paths (shared)
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/phase2_transformer/include)
link_directories(${CMAKE_SOURCE_DIR}/lib)

# ============================================================
# Phase 1: OpenCL Basics
# ============================================================
add_executable(vec_add         phase1_opencl/vec_add.c)
add_executable(01_local_memory phase1_opencl/01_local_memory.c)
add_executable(02_pipeline     phase1_opencl/02_pipeline.c)
add_executable(03_tuning       phase1_opencl/03_tuning.c)
add_executable(04_int8_vs_fp16 phase1_opencl/04_int8_vs_fp16.c)

foreach(tgt vec_add 01_local_memory 02_pipeline 03_tuning 04_int8_vs_fp16)
    target_link_libraries(${tgt} OpenCL)
endforeach()

# ============================================================
# Phase 2: Transformer Inference
# ============================================================
# Core primitives
add_executable(t01_gemm       phase2_transformer/01_gemm.c)
add_executable(t02_elewise    phase2_transformer/02_elementwise.c)
add_executable(t03_softmax    phase2_transformer/03_softmax.c)
add_executable(t04_layernorm  phase2_transformer/04_layernorm.c)
# Layer components
add_executable(t05_linear     phase2_transformer/05_linear.c)
add_executable(t06_attention  phase2_transformer/06_attention.c)
add_executable(t07_mha        phase2_transformer/07_mha.c)
add_executable(t08_ffn        phase2_transformer/08_ffn.c)
# Auxiliary modules
add_executable(t09_gemm_nt    phase2_transformer/09_gemm_nt.c)
add_executable(t10_transpose  phase2_transformer/10_transpose.c)
add_executable(t11_embedding  phase2_transformer/11_embedding.c)
add_executable(t12_mask_ops   phase2_transformer/12_mask_ops.c)
# GEMM optimization deep-dive
add_executable(t13_gemm_opt   phase2_transformer/13_gemm_opt.c)
add_executable(t14_precision  phase2_transformer/14_precision.c)
add_executable(t15_gemm_v2    phase2_transformer/15_gemm_v2.c)
# Full model assembly
add_executable(t16_assembly   phase2_transformer/16_assembly.c)
add_executable(t17_kv_cache   phase2_transformer/17_kv_cache.c)
# Optimizations
add_executable(t18_optimize   phase2_transformer/18_optimize.c)

set(TRANSFORMER_TARGETS
    t01_gemm t02_elewise t03_softmax t04_layernorm
    t05_linear t06_attention t07_mha t08_ffn
    t09_gemm_nt t10_transpose t11_embedding t12_mask_ops
    t13_gemm_opt t14_precision t15_gemm_v2 t16_assembly t17_kv_cache t18_optimize)

foreach(tgt ${TRANSFORMER_TARGETS})
    target_link_libraries(${tgt} OpenCL)
endforeach()
