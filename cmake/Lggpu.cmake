# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ilikara <3435193369@qq.com>
#
# LG200 kernel images -> C++ byte arrays inside ATen.
#
#   include(cmake/Lggpu.cmake)
#   lggpu_embed_kernels(LGGPU_KERNEL_SRCS KERNEL_DIR "${LGGPU_KERNEL_DIR}")
#   target_sources(aten_cpu PRIVATE ${LGGPU_KERNEL_SRCS})
#
# The images are never committed: the directory handed to this function is either
# a build-time output of the .cl -> .lgb step (lg200-llvm) or a prebuilt
# directory pointed at by LGGPU_KERNEL_DIR. Both end up as
# LggpuKernelLibraryData.cpp, which defines the byte arrays, the sorted table and
# the three accessors declared in LggpuKernelLibrary.h.

set(LGGPU_KERNEL_DIR "" CACHE PATH
    "Directory of prebuilt .lgb kernel images to embed when USE_LGGPU=ON")
set(LGGPU_LLVM_ROOT "" CACHE PATH
    "lg200-llvm checkout used to compile the in-tree .cl kernels when LGGPU_KERNEL_DIR is empty")
set(LGGPU_WRITE_HEADERS_PYTHON
    "${CMAKE_CURRENT_LIST_DIR}/../scripts/write_lggpu_headers.py"
    CACHE FILEPATH "Generator that embeds .lgb images into a C++ source")
set(LGGPU_BUILD_IMAGES_SCRIPT
    "${CMAKE_CURRENT_LIST_DIR}/../scripts/build_lggpu_images.sh"
    CACHE FILEPATH "Compiles the in-tree .cl kernels into .lgb images")

# lggpu_build_images(<out_var> OUT_DIR <dir>)
#
# Compiles the in-tree .cl sources (and the generators next to them) into .lgb
# images with lg200-llvm, which has to be pointed at by LGGPU_LLVM_ROOT. Returns
# the image directory in <out_var> and declares ATEN_LGGPU_IMAGES_TARGET, which
# produces a stamp file once every image is built.
function(lggpu_build_images out_var)
  cmake_parse_arguments(ARG "" "OUT_DIR" "" ${ARGN})
  if(NOT ARG_OUT_DIR)
    message(FATAL_ERROR "lggpu_build_images: OUT_DIR is required")
  endif()
  if(NOT LGGPU_LLVM_ROOT)
    message(FATAL_ERROR
      "lggpu_build_images: set LGGPU_LLVM_ROOT to the lg200-llvm checkout "
      "(needs tools/compile_opencl.py and build-libclc-native/spir64--.bc), or "
      "set LGGPU_KERNEL_DIR to prebuilt .lgb images instead.")
  endif()

  set(kernels_dir
      "${CMAKE_CURRENT_LIST_DIR}/../aten/src/ATen/native/lggpu/kernels")
  file(GLOB lggpu_kernel_sources CONFIGURE_DEPENDS "${kernels_dir}/*.cl"
       "${kernels_dir}/*.py")
  set(stamp "${ARG_OUT_DIR}/.lggpu-images.stamp")

  add_custom_command(
    OUTPUT "${stamp}"
    COMMAND "${CMAKE_COMMAND}" -E env "LGGPU_LLVM_ROOT=${LGGPU_LLVM_ROOT}"
            sh "${LGGPU_BUILD_IMAGES_SCRIPT}" "${ARG_OUT_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
    DEPENDS "${LGGPU_BUILD_IMAGES_SCRIPT}" ${lggpu_kernel_sources}
    COMMENT "Compiling LG200 kernel images into ${ARG_OUT_DIR}"
    VERBATIM)
  add_custom_target(ATEN_LGGPU_IMAGES_TARGET DEPENDS "${stamp}")

  set(${out_var} "${ARG_OUT_DIR}" PARENT_SCOPE)
endfunction()

# lggpu_embed_kernels(<out_var> KERNEL_DIR <dir> [MANIFEST <file>]
#                     [MANIFEST_OUT <file>] [EXTRA_DEPENDS <files...>]
#                     [GENERATED TRUE])
#
# Appends the generated source path to <out_var>. Fails when the directory holds
# no usable image: an empty embedding would make every dispatch look for a kernel
# that is not there. GENERATED TRUE says the directory is produced by
# lggpu_build_images() at build time, so it is not required to exist yet at
# configure time (the generator still fails loudly if it finds no image). It
# needs a value: a one-value keyword passed bare is not defined at all.
# MANIFEST_OUT writes the JSON manifest that work/tools/lggpu_kernel_audit.py
# --manifest checks against the runtime-reachable image names.
function(lggpu_embed_kernels out_var)
  cmake_parse_arguments(ARG "" "KERNEL_DIR;MANIFEST;MANIFEST_OUT;GENERATED"
                        "EXTRA_DEPENDS" ${ARGN})
  if(NOT ARG_KERNEL_DIR)
    message(FATAL_ERROR "lggpu_embed_kernels: KERNEL_DIR is required")
  endif()
  if(NOT ARG_GENERATED AND NOT EXISTS "${ARG_KERNEL_DIR}")
    message(FATAL_ERROR
      "lggpu_embed_kernels: kernel dir '${ARG_KERNEL_DIR}' does not exist. "
      "Point LGGPU_KERNEL_DIR at prebuilt .lgb images or build them first.")
  endif()

  set(generated
      "${CMAKE_BINARY_DIR}/aten/src/ATen/native/lggpu/LggpuKernelLibraryData.cpp")
  set(manifest_args)
  if(ARG_MANIFEST)
    list(APPEND manifest_args --manifest "${ARG_MANIFEST}")
  endif()
  set(outputs "${generated}")
  if(ARG_MANIFEST_OUT)
    list(APPEND manifest_args --manifest-out "${ARG_MANIFEST_OUT}")
    list(APPEND outputs "${ARG_MANIFEST_OUT}")
  endif()

  # find_package(Python3) sets Python3_EXECUTABLE; Python_EXECUTABLE only exists
  # for the legacy FindPythonInterp. An empty first argument makes CMake drop the
  # whole COMMAND silently, so resolve it explicitly and fail loudly otherwise.
  if(Python3_EXECUTABLE)
    set(lggpu_python "${Python3_EXECUTABLE}")
  elseif(Python_EXECUTABLE)
    set(lggpu_python "${Python_EXECUTABLE}")
  else()
    message(FATAL_ERROR
      "lggpu_embed_kernels: no Python interpreter; call "
      "find_package(Python3 COMPONENTS Interpreter REQUIRED) first")
  endif()

  add_custom_command(
    OUTPUT ${outputs}
    COMMAND "${lggpu_python}" "${LGGPU_WRITE_HEADERS_PYTHON}"
            --kernel-dir "${ARG_KERNEL_DIR}"
            --out "${generated}"
            ${manifest_args}
    DEPENDS "${LGGPU_WRITE_HEADERS_PYTHON}" ${ARG_EXTRA_DEPENDS}
    COMMENT "Embedding LG200 kernel images from ${ARG_KERNEL_DIR}"
    VERBATIM)

  set(${out_var} "${generated}" PARENT_SCOPE)
endfunction()
