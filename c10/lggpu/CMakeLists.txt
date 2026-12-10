# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ilikara <3435193369@qq.com>
#
# The cleanroom KCD layer, compiled into c10 when USE_LGGPU is on.
#
# It is C, and it has to stay visible to the torch_cpu translation units that
# use it (the LGGPU kernels in ATen/native/lggpu and c10/lggpu/alloc). c10 compiles
# with -fvisibility=hidden, so the visibility override is applied in
# c10/CMakeLists.txt -- source-file properties are directory-scoped and only
# take effect for the directory that owns the target, which is c10, not this one.
set(LGGPU_KCD_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/kcd/lggpu_kcd.c
    ${CMAKE_CURRENT_SOURCE_DIR}/kcd/lggpu_kcd_launch.c
    PARENT_SCOPE)

target_sources(c10 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/kcd/lggpu_kcd.c
    ${CMAKE_CURRENT_SOURCE_DIR}/kcd/lggpu_kcd_launch.c
    # The device-guard registration.  It deliberately sits outside
    # c10/lggpu/*.cpp, which c10/CMakeLists.txt globs into c10 for every build:
    # this subdirectory is only added when USE_LGGPU is on, so a backend-off
    # build keeps refusing getDeviceGuardImpl(DeviceType::LGGPU).
    ${CMAKE_CURRENT_SOURCE_DIR}/guard/LggpuGuard.cpp
    # Same reason for the pools and the allocator: they reference the KCD
    # layer, which a backend-off build does not compile, and the allocator
    # registration must not happen there either.
    ${CMAKE_CURRENT_SOURCE_DIR}/alloc/LggpuCachingAllocator.cpp
    # Device count / availability / properties read the pool's device.
    ${CMAKE_CURRENT_SOURCE_DIR}/alloc/LggpuFunctions.cpp)
target_include_directories(c10 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kcd)
