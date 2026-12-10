// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <c10/macros/Export.h>

namespace c10::lggpu {

// The extension installs its synchronization callback when it loads. ATen's
// native LGGPU kernels use this gate before reading or writing a UMA mapping,
// without taking a link-time dependency on the extension.
using SyncBeforeHostReadHandler = void (*)();

C10_API void SetSyncBeforeHostReadHandler(SyncBeforeHostReadHandler handler);

// Calls the installed handler. Fails loudly if an LGGPU tensor exists before
// the backend extension has registered its runtime.
C10_API void SyncBeforeHostRead();

// The same drain, for the device guard (stream/event query and synchronize).
// Unlike SyncBeforeHostRead() this must NOT fail when nothing is installed:
// the guard is registered by c10 itself, so it has to answer before any
// backend exists, and with no backend there is no in-flight work to wait for.
// The handler is installed by the extension's ensure_registered().
using DeviceSynchronizeHandler = void (*)();

C10_API void SetDeviceSynchronizeHandler(DeviceSynchronizeHandler handler);

// Calls the installed handler, or returns immediately when none is installed.
C10_API void DeviceSynchronize();

} // namespace c10::lggpu
