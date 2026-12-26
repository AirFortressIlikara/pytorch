// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// The LGGPU device guard.  It lives in c10 and is registered by
// LggpuGuard.cpp, so torch.Stream / torch.Event / torch.accelerator work for
// DeviceType::LGGPU as soon as libc10 is built with USE_LGGPU=ON.  The device,
// stream and event semantics come from lggpu-rt (lggpu_rt_sync.h); this class
// is the c10 adapter around them.  The stream side is single-device,
// single-stream and has host-side events, because the hardware has no second
// queue and no device timestamp.
#pragma once

#include <c10/core/DeviceCapability.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/lggpu/LggpuFunctions.h>
#include <c10/lggpu/LggpuRuntime.h>
#include <c10/lggpu/LggpuStream.h>
#include <lggpu_rt_sync.h>
#include <c10/util/Exception.h>

namespace c10::lggpu {

struct C10_API LggpuGuardImpl final : c10::impl::DeviceGuardImplInterface {
  static constexpr c10::DeviceType static_type = c10::DeviceType::LGGPU;

  c10::DeviceType type() const override {
    return static_type;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.is_lggpu(), "Expected a LGGPU device, got ", d);
    TORCH_CHECK(
        lggpu_rt_set_device(d.index()) == 0,
        "LG200 has exactly one device (index 0)");
    return c10::Device(static_type, 0);
  }

  c10::Device getDevice() const override {
    return c10::Device(
        static_type,
        static_cast<c10::DeviceIndex>(lggpu_rt_get_device()));
  }

  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.is_lggpu(), "Expected a LGGPU device, got ", d);
    TORCH_CHECK(
        lggpu_rt_set_device(d.index()) == 0,
        "LG200 has exactly one device (index 0)");
  }

  void uncheckedSetDevice(c10::Device) const noexcept override {}

  c10::Stream getStream(c10::Device) const noexcept override {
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
    return static_cast<c10::DeviceIndex>(lggpu_rt_device_count());
  }

  c10::DeviceCapability getDeviceCapability(c10::Device) const override {
    return c10::DeviceCapability();
  }

  void synchronizeStream(const c10::Stream&) const override {
    TORCH_CHECK(lggpu_rt_stream_sync() == 0, "LGGPU stream synchronize failed");
  }

  // Deferred elementwise dispatches have no completion witness to poll, so a
  // query cannot answer "not yet" without guessing; it drains and reports
  // true.  The drain runs the consumer-installed sync callback.
  bool queryStream(const c10::Stream&) const override {
    const int rc = lggpu_rt_stream_query();
    TORCH_CHECK(rc >= 0, "LGGPU stream query failed: ", rc);
    return rc != 0;
  }

  void synchronizeDevice(const c10::DeviceIndex) const override {
    TORCH_CHECK(lggpu_rt_stream_sync() == 0, "LGGPU device synchronize failed");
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
      *event = lggpu_rt_event_create();
      TORCH_CHECK(*event != nullptr, "LGGPU event creation failed");
    }
    const int rc = lggpu_rt_event_record(
        static_cast<lggpu_rt_event*>(*event),
        (flag & c10::EventFlag::TIMING) != 0);
    TORCH_CHECK(rc == 0, "LGGPU event record failed: ", rc);
  }

  void block(void* event, const c10::Stream&) const override {
    const int rc = lggpu_rt_event_synchronize(
        static_cast<const lggpu_rt_event*>(event));
    TORCH_CHECK(rc == 0, "LGGPU event block failed: ", rc);
  }

  bool queryEvent(void* event) const override {
    const int rc =
        lggpu_rt_event_query(static_cast<const lggpu_rt_event*>(event));
    TORCH_CHECK(rc >= 0, "LGGPU event query failed: ", rc);
    return rc != 0;
  }

  void synchronizeEvent(void* event) const override {
    const int rc = lggpu_rt_event_synchronize(
        static_cast<const lggpu_rt_event*>(event));
    TORCH_CHECK(rc == 0, "LGGPU event synchronize failed: ", rc);
  }

  void destroyEvent(void* event, const c10::DeviceIndex)
      const noexcept override {
    lggpu_rt_event_destroy(static_cast<lggpu_rt_event*>(event));
  }

  double elapsedTime(void* event1, void* event2, const c10::DeviceIndex)
      const override {
    double ms = 0.0;
    const int rc = lggpu_rt_event_elapsed_ms(
        static_cast<const lggpu_rt_event*>(event1),
        static_cast<const lggpu_rt_event*>(event2),
        &ms);
    TORCH_CHECK(
        rc == 0,
        "LGGPU elapsedTime needs two events recorded with enable_timing=True");
    return ms;
  }
};

} // namespace c10::lggpu
