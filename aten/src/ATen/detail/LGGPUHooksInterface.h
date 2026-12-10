#pragma once

#include <ATen/detail/AcceleratorHooksInterface.h>

#include <c10/core/Allocator.h>
#include <c10/core/Device.h>
#include <c10/core/Storage.h>
#include <c10/util/Exception.h>

namespace at {

// The LGGPU (Loongson LG200) counterpart of PrivateUse1HooksInterface. An
// out-of-tree backend registers one implementation with
// RegisterLGGPUHooksInterface() and then owns DeviceType::LGGPU: the allocator
// (c10::SetAllocator), the device guard (C10_REGISTER_GUARD_IMPL) and the
// dispatch keys are all separate registrations, exactly as for PrivateUse1.
struct TORCH_API LGGPUHooksInterface : AcceleratorHooksInterface {
#define FAIL_LGGPUHOOKS_FUNC(func)                        \
  TORCH_CHECK_NOT_IMPLEMENTED(                            \
      false,                                              \
      "You should register `LGGPUHooksInterface`",        \
      "by `RegisterLGGPUHooksInterface` and implement `", \
      func,                                               \
      "` at the same time for LGGPU.");

  ~LGGPUHooksInterface() override = default;

  bool isBuilt() const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  bool isAvailable() const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  const at::Generator& getDefaultGenerator(
      c10::DeviceIndex /*device_index*/) const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  Generator getNewGenerator(
      [[maybe_unused]] DeviceIndex device_index = -1) const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  at::Device getDeviceFromPtr(void* /*data*/) const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  bool isPinnedPtr(const void* /*data*/) const override {
    return false;
  }

  Allocator* getPinnedMemoryAllocator() const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  bool hasPrimaryContext(DeviceIndex /*device_index*/) const override {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

  void init() const override {}

  // Called by resize_bytes_nocuda() for DeviceType::LGGPU. The PrivateUse1
  // variant of this hook is resizePrivateUse1Bytes; the contract is the same:
  // refuse a non-resizable storage, allocate the new size and keep the old
  // contents.
  virtual void resizeLGGPUBytes(
      const c10::Storage& /*storage*/,
      size_t /*newsize*/) const {
    FAIL_LGGPUHOOKS_FUNC(__func__);
  }

#undef FAIL_LGGPUHOOKS_FUNC
};

TORCH_API void RegisterLGGPUHooksInterface(at::LGGPUHooksInterface* hook_);

TORCH_API bool isLGGPUHooksRegistered();

namespace detail {

TORCH_API const at::LGGPUHooksInterface& getLGGPUHooks();

} // namespace detail

} // namespace at
