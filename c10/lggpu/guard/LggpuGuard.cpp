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

namespace c10::lggpu {

C10_REGISTER_GUARD_IMPL(LGGPU, LggpuGuardImpl);

} // namespace c10::lggpu
