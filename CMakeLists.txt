cmake_minimum_required(VERSION 3.24)
project(av1cuda LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Tables and transform kernels are generated from the AV1 specification sources.
set(SPEC_DIR ${CMAKE_SOURCE_DIR}/third_party/av1-spec)
set(GEN_DIR ${CMAKE_BINARY_DIR}/gen)
add_custom_command(
  OUTPUT ${GEN_DIR}/av1c_spec_tables.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_spec_tables.py ${SPEC_DIR}
          ${GEN_DIR}/av1c_spec_tables.h
  DEPENDS ${CMAKE_SOURCE_DIR}/tools/gen_spec_tables.py
  VERBATIM)
add_custom_command(
  OUTPUT ${GEN_DIR}/av1c_txfm_gen.h ${GEN_DIR}/av1c_txfm_avx2_gen.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_txfm.py ${SPEC_DIR}
          ${GEN_DIR}/av1c_txfm_gen.h
  DEPENDS ${CMAKE_SOURCE_DIR}/tools/gen_txfm.py
  VERBATIM)
add_custom_target(av1c_gen DEPENDS ${GEN_DIR}/av1c_spec_tables.h ${GEN_DIR}/av1c_txfm_gen.h)

# The pixel stages of inter frames also run as CUDA kernels when a CUDA
# compiler is available. They are compiled for the GPU of this machine unless
# CMAKE_CUDA_ARCHITECTURES names others, e.g. -DCMAKE_CUDA_ARCHITECTURES=61 or
# "50;61;75;86;89;120" for a binary that runs on every generation.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
include(CheckLanguage)
check_language(CUDA)
option(AV1C_CUDA "Build the CUDA pixel stages" ON)
if(AV1C_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(AV1C_CUDA_SOURCES src/enc/inter_cuda.cu src/enc/nvdec.cu)
else()
  set(AV1C_CUDA_SOURCES)
endif()

add_library(av1c STATIC
  src/common/frame.cpp
  src/enc/encoder.cpp
  src/enc/lookahead.cpp
  src/enc/inter_cpu.cpp
  ${AV1C_CUDA_SOURCES})
if(AV1C_CUDA_SOURCES)
  target_compile_definitions(av1c PUBLIC AV1C_CUDA)
  # The NVDECODE API (hardware decoding), loaded from the driver at run time.
  target_include_directories(av1c PRIVATE ${CMAKE_SOURCE_DIR}/third_party/nv-codec-headers/include)
  target_link_libraries(av1c PRIVATE ${CMAKE_DL_LIBS})
endif()
add_dependencies(av1c av1c_gen)
target_include_directories(av1c PUBLIC ${GEN_DIR} ${CMAKE_SOURCE_DIR}/src)
option(AV1C_CHECK_TXFM_RANGE "Count inverse transform range violations" OFF)
if(AV1C_CHECK_TXFM_RANGE)
  target_compile_definitions(av1c PUBLIC AV1C_CHECK_TXFM_RANGE)
endif()
if(MSVC)
  target_compile_options(av1c PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/W3;/wd4996;/wd4244;/wd4267>)
endif()

add_executable(av1cuda src/app/main.cpp)
target_link_libraries(av1cuda PRIVATE av1c)

# Checks the AVX2 kernels of the CPU paths against the scalar code.
add_executable(simd_check tests/simd_check.cpp)
target_link_libraries(simd_check PRIVATE av1c)
