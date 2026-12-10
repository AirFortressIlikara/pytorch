// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <c10/lggpu/LggpuRuntime.h>

#include <c10/util/Exception.h>

#include <mutex>

namespace c10::lggpu {

namespace {
SyncBeforeHostReadHandler handler = nullptr;
DeviceSynchronizeHandler device_handler = nullptr;
std::mutex handler_mutex;
} // namespace

void SetSyncBeforeHostReadHandler(SyncBeforeHostReadHandler new_handler) {
  std::lock_guard<std::mutex> lock(handler_mutex);
  handler = new_handler;
}

void SyncBeforeHostRead() {
  SyncBeforeHostReadHandler current = nullptr;
  {
    std::lock_guard<std::mutex> lock(handler_mutex);
    current = handler;
  }
  TORCH_CHECK(
      current != nullptr,
      "LGGPU runtime is not initialized: the backend extension has not "
      "registered its host-read synchronization handler");
  current();
}

void SetDeviceSynchronizeHandler(DeviceSynchronizeHandler new_handler) {
  std::lock_guard<std::mutex> lock(handler_mutex);
  device_handler = new_handler;
}

void DeviceSynchronize() {
  DeviceSynchronizeHandler current = nullptr;
  {
    std::lock_guard<std::mutex> lock(handler_mutex);
    current = device_handler;
  }
  // No backend means no queued dispatch, so there is nothing to wait for.
  if (current != nullptr) {
    current();
  }
}

} // namespace c10::lggpu
