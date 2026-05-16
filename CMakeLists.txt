cmake_minimum_required(VERSION 3.10)
project(opencl_infer C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Target OpenCL 3.0 (matches device support)
add_definitions(-DCL_TARGET_OPENCL_VERSION=300)

# Include and library paths (all inside project)
include_directories(${CMAKE_SOURCE_DIR}/include)
link_directories(${CMAKE_SOURCE_DIR}/lib)

add_executable(vec_add src/vec_add.c)
target_link_libraries(vec_add OpenCL)
