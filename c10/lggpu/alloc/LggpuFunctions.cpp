// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Lives in c10/lggpu/alloc/, not c10/lggpu/: it reads the pool's device, and
// c10/CMakeLists.txt globs c10/lggpu/*.cpp into c10 for every build, while the
// pool and the KCD layer only exist when USE_LGGPU is on.
#include <c10/lggpu/LggpuCachingAllocator.h>
#include <c10/lggpu/LggpuFunctions.h>

namespace c10::lggpu {

c10::DeviceIndex deviceCount() {
  return 1;
}

bool isAvailable() {
  return g_pool.is_live();
}

LggpuDeviceProp getDeviceProperties() {
  LggpuDeviceProp prop;
  lggpu_kcd_device* dev = g_pool.ensure_dev();
  if (dev == nullptr) {
    return prop;
  }
  prop.gpu_id = dev->gpu_id;
  prop.gpuvm_base = dev->gpuvm_base;
  prop.drm_fd = dev->drm_fd;
  prop.active_queues = dev->active_queues;
  return prop;
}

} // namespace c10::lggpu
