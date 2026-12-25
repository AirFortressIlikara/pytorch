#include <ATen/detail/LGGPUHooksInterface.h>

#include <mutex>

namespace at {

static LGGPUHooksInterface* lggpu_hooks = nullptr;
static std::mutex _lggpu_hooks_mutex_lock;

TORCH_API void RegisterLGGPUHooksInterface(at::LGGPUHooksInterface* hook_) {
  std::lock_guard<std::mutex> lock(_lggpu_hooks_mutex_lock);
  TORCH_CHECK(
      lggpu_hooks == nullptr,
      "LGGPUHooksInterface only could be registered once.");
  lggpu_hooks = hook_;
}

TORCH_API bool isLGGPUHooksRegistered() {
  return lggpu_hooks != nullptr;
}

namespace detail {

TORCH_API const at::LGGPUHooksInterface& getLGGPUHooks() {
  if (lggpu_hooks == nullptr) {
    static const LGGPUHooksInterface default_lggpu_hooks;
    return default_lggpu_hooks;
  }
  return *lggpu_hooks;
}

} // namespace detail

} // namespace at
