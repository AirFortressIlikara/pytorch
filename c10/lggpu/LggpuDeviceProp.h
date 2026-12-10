// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <cstdint>

namespace c10::lggpu {

// What the KCD layer can tell us about the one LG200 device.  There is no
// multi-GPU support, so there is no index here.
struct LggpuDeviceProp {
  const char* name = "Loongson LG200";
  uint32_t gpu_id = 0; // driver-assigned, matches /sys/class/kfd
  uint64_t gpuvm_base = 0; // base of the GPU VA window the driver maps
  int drm_fd = -1; // render node the BOs are CPU-mapped through
  int active_queues = 0; // single-active-queue rule (hang pattern T1)
  // GTT and host RAM are the same physical pages on this device, so a device
  // allocation is also a host allocation and a device->host copy is a memcpy.
  bool unified_memory = true;
};

} // namespace c10::lggpu
