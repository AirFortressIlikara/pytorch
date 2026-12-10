// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <c10/core/Device.h>
#include <c10/lggpu/LggpuDeviceProp.h>
#include <c10/macros/Export.h>

namespace c10::lggpu {

// LG200 exposes exactly one device.  It counts as a device even when the KCD VM
// cannot be acquired, because the allocator then falls back to host memory and
// the backend still answers correctly on the UMA mapping -- only GPU kernels
// stop running, which is what isAvailable() reports.
C10_API c10::DeviceIndex deviceCount();

// True once the KCD VM is up, i.e. once a dispatch can actually reach the GPU.
// False means the pool fell back to host malloc ("NO GPU kernels will run!").
C10_API bool isAvailable();

// Zeroed defaults when the VM is not up; call isAvailable() to tell the two
// apart.
C10_API LggpuDeviceProp getDeviceProperties();

} // namespace c10::lggpu
