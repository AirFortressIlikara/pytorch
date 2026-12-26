# CMake toolchain file for cross-compiling PyTorch for LoongArch64 (LG200 / 2K3000)
# Usage:
#   LOONGARCH64_CROSS_PREFIX=loongarch64-linux-gnu- \
#   LOONGARCH64_SYSROOT=/path/to/sysroot \
#   cmake -S . -B build-loongarch64 \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/LoongArch64Toolchain.cmake ...
# Defaults below target AOSC OS cross-root layout and can be overridden via env.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR loongarch64)

if(DEFINED ENV{LOONGARCH64_CROSS_PREFIX})
  set(_LG_PREFIX "$ENV{LOONGARCH64_CROSS_PREFIX}")
else()
  set(_LG_PREFIX "loongarch64-aosc-linux-gnu-")
endif()

if(DEFINED ENV{LOONGARCH64_SYSROOT})
  set(_LG_SYSROOT "$ENV{LOONGARCH64_SYSROOT}")
else()
  set(_LG_SYSROOT "/var/ab/cross-root/loongarch64")
endif()

set(CMAKE_C_COMPILER   "${_LG_PREFIX}gcc")
set(CMAKE_CXX_COMPILER "${_LG_PREFIX}g++")

set(CMAKE_SYSROOT "${_LG_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH "${_LG_SYSROOT}")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
