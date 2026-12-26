# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ilikara <3435193369@qq.com>
#
# LGGPU c10 integration when USE_LGGPU=ON: links the shared lggpu-rt runtime
# directly and exposes lggpu-rt headers with zero in-tree mirrored copies.

set(LGGPU_RT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../lggpu-rt"
    CACHE PATH "Root directory of the shared lggpu-rt checkout")
set(LGGPU_RT_INCLUDE_DIR "${LGGPU_RT_DIR}/include"
    CACHE PATH "Directory holding shared lggpu-rt public headers")
set(LGGPU_RT_KCD_DIR "${LGGPU_RT_DIR}/src/kcd"
    CACHE PATH "Directory holding shared lggpu-rt KCD headers")
set(LGGPU_RT_BUILD_DIR "${LGGPU_RT_DIR}/build-loongarch64"
    CACHE PATH "Build directory containing liblggpu_rt.so and liblggpu_pack.a")
set(LGGPU_RT_LIB "${LGGPU_RT_BUILD_DIR}/liblggpu_rt.so"
    CACHE FILEPATH "Shared lggpu-rt runtime library")
set(LGGPU_BLAS_LIB "${LGGPU_RT_BUILD_DIR}/liblggpu_blas.so"
    CACHE FILEPATH "Shared lggpu-blas operator library")
set(LGGPU_PACK_LIB "${LGGPU_RT_BUILD_DIR}/liblggpu_pack.a"
    CACHE FILEPATH "Static lggpu_pack LSX/host packing archive")

foreach(_req IN ITEMS
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_sync.h"
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_mem.h"
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_host.h"
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_cache.h"
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_image.h"
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_pool.h"
    "${LGGPU_RT_INCLUDE_DIR}/lggpu_rt_pack.h"
    "${LGGPU_RT_KCD_DIR}/lggpu_kcd.h"
    "${LGGPU_RT_KCD_DIR}/lggpu_kcd_launch.h"
    "${LGGPU_RT_LIB}"
    "${LGGPU_BLAS_LIB}"
    "${LGGPU_PACK_LIB}")
  if(NOT EXISTS "${_req}")
    message(FATAL_ERROR
            "missing shared lggpu-rt artifact ${_req}; build lggpu-rt or pass -DLGGPU_RT_BUILD_DIR=...")
  endif()
endforeach()

set(LGGPU_STAGED_RT_LIB "${CMAKE_BINARY_DIR}/lib/liblggpu_rt.so")
set(LGGPU_STAGED_BLAS_LIB "${CMAKE_BINARY_DIR}/lib/liblggpu_blas.so")
add_custom_command(
    OUTPUT "${LGGPU_STAGED_RT_LIB}" "${LGGPU_STAGED_BLAS_LIB}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${LGGPU_RT_LIB}" "${LGGPU_STAGED_RT_LIB}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${LGGPU_BLAS_LIB}" "${LGGPU_STAGED_BLAS_LIB}"
    DEPENDS "${LGGPU_RT_LIB}" "${LGGPU_BLAS_LIB}"
    COMMENT "Staging shared liblggpu_rt.so and liblggpu_blas.so into Torch build lib/"
    VERBATIM)
add_custom_target(lggpu_rt_stage DEPENDS "${LGGPU_STAGED_RT_LIB}" "${LGGPU_STAGED_BLAS_LIB}")

target_sources(c10 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/config/LggpuConfig.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/guard/LggpuGuard.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/alloc/LggpuCachingAllocator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/alloc/LggpuFunctions.cpp)

target_include_directories(c10 PUBLIC
    $<BUILD_INTERFACE:${LGGPU_RT_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${LGGPU_RT_KCD_DIR}>)

target_link_libraries(c10 PUBLIC "${LGGPU_RT_LIB}")
add_dependencies(c10 lggpu_rt_stage)

set(LGGPU_RT_SINGLE_SOURCE_GUARD
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../work/tools/lggpu_rt_single_source_guard.sh"
    CACHE FILEPATH "Guard script checking that no mirrored lggpu-rt headers exist")
if(EXISTS "${LGGPU_RT_SINGLE_SOURCE_GUARD}")
  add_custom_target(lggpu_rt_single_source_guard
      COMMAND sh "${LGGPU_RT_SINGLE_SOURCE_GUARD}" "${LGGPU_RT_INCLUDE_DIR}" "${LGGPU_RT_KCD_DIR}"
      COMMENT "Checking single-source lggpu-rt headers (zero mirrored copies)"
      VERBATIM)
  add_dependencies(c10 lggpu_rt_single_source_guard)
else()
  message(WARNING
          "lggpu-rt single-source guard not found at ${LGGPU_RT_SINGLE_SOURCE_GUARD}")
endif()
