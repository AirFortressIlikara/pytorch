// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// The LGGPU device guard.  It lives in c10 and is registered by
// LggpuGuard.cpp, so torch.Stream / torch.Event / torch.accelerator work for
// DeviceType::LGGPU as soon as libc10 is built with USE_LGGPU=ON -- the backend
// extension only has to install the drain handler.
#pragma once

#include <c10/core/DeviceCapability.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/lggpu/LggpuFunctions.h>
#include <c10/lggpu/LggpuRuntime.h>
#include <c10/lggpu/LggpuStream.h>
#include <c10/util/Exception.h>

#include <chrono>

namespace c10::lggpu {

// LG200 has no device-side timestamp and exactly one stream, so an "event" is a
// host-side marker.  With EventFlag::TIMING the record drains the queue before
// stamping the host clock, which makes elapsedTime() the host-observed gap
// between two fully retired points; without it record() stays cheap and the
// drain happens in query()/block()/synchronize().  Nothing here guesses
// completion: a query that cannot prove the work retired drains instead.
struct LggpuEventState {
  bool recorded = false;
  bool timed = false;
  std::chrono::steady_clock::time_point stamp{};
};

struct C10_API LggpuGuardImpl final : c10::impl::DeviceGuardImplInterface {
  static constexpr c10::DeviceType static_type = c10::DeviceType::LGGPU;

  c10::DeviceType type() const override {
    return static_type;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.is_lggpu(), "Expected a LGGPU device, got ", d);
    TORCH_CHECK(d.index() == 0, "LG200 has exactly one device (index 0)");
    return c10::Device(static_type, 0);
  }
  c10::Device getDevice() const override {
    return c10::Device(static_type, 0);
  }
  void setDevice(c10::Device d) const override {
    TORCH_CHECK(
        d.is_lggpu() && d.index() == 0,
        "LG200 has exactly one device (index 0)");
  }
  void uncheckedSetDevice(c10::Device) const noexcept override {}

  c10::Stream getStream(c10::Device) const noexcept override {
    // Qualified: the member getDefaultStream(c10::Device) below would hide the
    // namespace-scope one.
    return c10::lggpu::getDefaultStream();
  }
  c10::Stream getNewStream(c10::Device d, int) const override {
    return getStream(d);
  }
  c10::Stream getDefaultStream(c10::Device d) const override {
    return getStream(d);
  }
  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }
  c10::DeviceIndex deviceCount() const noexcept override {
    return c10::lggpu::deviceCount();
  }
  c10::DeviceCapability getDeviceCapability(c10::Device) const override {
    return c10::DeviceCapability();
  }
  void synchronizeStream(const c10::Stream&) const override {
    DeviceSynchronize();
  }
  // Deferred elementwise dispatches have no completion witness to poll, so a
  // query cannot answer "not yet" without guessing; it drains and reports true.
  bool queryStream(const c10::Stream&) const override {
    DeviceSynchronize();
    return true;
  }
  void synchronizeDevice(const c10::DeviceIndex) const override {
    DeviceSynchronize();
  }

  void record(
      void** event,
      const c10::Stream& stream,
      const c10::DeviceIndex,
      const c10::EventFlag flag) const override {
    TORCH_CHECK(
        stream.device_type() == static_type,
        "LGGPU events can only be recorded on an LGGPU stream");
    TORCH_CHECK(
        !(flag & c10::EventFlag::INTERPROCESS),
        "LGGPU events cannot be shared between processes");
    if (*event == nullptr) {
      *event = new LggpuEventState();
    }
    auto* state = static_cast<LggpuEventState*>(*event);
    state->recorded = true;
    state->timed = flag & c10::EventFlag::TIMING;
    if (state->timed) {
      DeviceSynchronize();
      state->stamp = std::chrono::steady_clock::now();
    }
  }
  void block(void* event, const c10::Stream&) const override {
    if (event == nullptr || !static_cast<LggpuEventState*>(event)->recorded) {
      return;
    }
    DeviceSynchronize();
  }
  bool queryEvent(void* event) const override {
    if (event == nullptr || !static_cast<LggpuEventState*>(event)->recorded) {
      return true;
    }
    DeviceSynchronize();
    return true;
  }
  void synchronizeEvent(void* event) const override {
    if (event == nullptr || !static_cast<LggpuEventState*>(event)->recorded) {
      return;
    }
    DeviceSynchronize();
  }
  void destroyEvent(void* event, const c10::DeviceIndex)
      const noexcept override {
    delete static_cast<LggpuEventState*>(event);
  }
  double elapsedTime(void* event1, void* event2, const c10::DeviceIndex)
      const override {
    const auto* begin = static_cast<const LggpuEventState*>(event1);
    const auto* end = static_cast<const LggpuEventState*>(event2);
    TORCH_CHECK(
        begin != nullptr && end != nullptr && begin->timed && end->timed,
        "LGGPU elapsedTime needs two events recorded with enable_timing=True");
    return std::chrono::duration<double, std::milli>(end->stamp - begin->stamp)
        .count();
  }
};

} // namespace c10::lggpu
