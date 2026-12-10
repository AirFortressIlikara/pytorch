// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <c10/core/Device.h>
#include <c10/core/Stream.h>
#include <c10/macros/Export.h>

namespace c10::lggpu {

// LG200 has exactly one stream and no priority levels: the queue is a single
// ring, and the single-active-queue rule (hang pattern T1) forbids a second
// one.  Every stream handle a caller can construct therefore denotes this one,
// which is why the device guard's exchangeStream is a no-op and why a stream
// with a priority cannot be honoured.
constexpr int kMinStreamPriority = 0;
constexpr int kMaxStreamPriority = 0;

C10_API c10::Stream getDefaultStream();

} // namespace c10::lggpu
