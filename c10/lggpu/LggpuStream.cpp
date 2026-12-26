// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// No KCD reference, so this one is safe under c10/lggpu/*.cpp, which
// c10/CMakeLists.txt globs into c10 for every build.
#include <c10/lggpu/LggpuStream.h>

namespace c10::lggpu {

c10::Stream getDefaultStream() {
  return c10::Stream(
      c10::Stream::DEFAULT, c10::Device(c10::DeviceType::LGGPU, 0));
}

} // namespace c10::lggpu
