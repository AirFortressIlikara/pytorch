// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Registers the LGGPU device guard from c10.  This file is NOT under
// c10/lggpu/*.cpp, which c10/CMakeLists.txt globs unconditionally; it is added
// by c10/lggpu/CMakeLists.txt, which is only reached when USE_LGGPU is on.
// That keeps a backend-off build refusing
// getDeviceGuardImpl(DeviceType::LGGPU), exactly as before, without paying for
// a target-wide compile definition.
#include <c10/lggpu/LggpuGuard.h>
#include <c10/lggpu/LggpuRuntime.h>

namespace {

// The guard's stream/event API drains the runtime queue via its own callback.
// The backend still installs DeviceSynchronize to drain the deferred
// elementwise dispatches that the runtime does not know about.
int LggpuGuardSync() {
  c10::lggpu::DeviceSynchronize();
  return 0;
}

struct LggpuGuardSyncBootstrap {
  LggpuGuardSyncBootstrap() {
    lggpu_rt_set_sync_callback(&LggpuGuardSync);
  }
};

const LggpuGuardSyncBootstrap lggpu_guard_sync_bootstrap;

} // namespace

namespace c10::lggpu {

C10_REGISTER_GUARD_IMPL(LGGPU, LggpuGuardImpl);

} // namespace c10::lggpu
