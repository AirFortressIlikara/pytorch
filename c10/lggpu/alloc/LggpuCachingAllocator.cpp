// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// The one translation unit that owns the LGGPU pools, the allocator and its
// registration.  It is deliberately NOT under c10/lggpu/*.cpp, which
// c10/CMakeLists.txt globs into c10 for every build: this subdirectory is only
// added when USE_LGGPU is on, so a backend-off build neither registers an
// allocator for DeviceType::LGGPU nor has to link the KCD layer.
#include <c10/lggpu/LggpuCachingAllocator.h>

#include <atomic>

namespace c10::lggpu {

KcdPool g_pool;
VramWeightPool g_vram_pool;
LggpuAllocator g_allocator;
LggpuAllocStats g_alloc_stats;

namespace {
// Installed once by the backend extension before it allocates anything, read
// on every free.
std::atomic<BoFreeHook> bo_free_hook{nullptr};
std::atomic<HostFreeHook> host_free_hook{nullptr};
} // namespace

void SetBoFreeHook(BoFreeHook hook) {
  bo_free_hook.store(hook);
}

void SetHostFreeHook(HostFreeHook hook) {
  host_free_hook.store(hook);
}

void NotifyBoFree(const BoCtx* bo) {
  if (const BoFreeHook hook = bo_free_hook.load()) {
    hook(bo);
  }
}

void NotifyHostFree(const void* p) {
  if (const HostFreeHook hook = host_free_hook.load()) {
    hook(p);
  }
}

int64_t LggpuReservedBytes() {
  return static_cast<int64_t>(g_pool.driver_gtt_bytes()) +
      static_cast<int64_t>(std::get<0>(g_vram_pool.state()));
}

void LggpuAllocator::deleter(void* p) {
  g_alloc_stats.on_free(malloc_usable_size(p), false);
  // A fallback allocation is never a cache source (the device paths gate on
  // BoOf), but its address can still be in the version table; drop the entry
  // or the table grows with every transient host tensor.
  NotifyHostFree(p);
  std::free(p);
}

void LggpuAllocator::bo_deleter(void* ctx) {
  BoCtx* bo = static_cast<BoCtx*>(ctx);
  g_alloc_stats.on_free(static_cast<size_t>(bo->size), true);
  // Under async/deferred mode a dispatch that writes this BO may still be
  // queued; returning it to the pool would let the next allocation claim the
  // same VA while the old kernel is still running (the MoE pack UAF).  Drain
  // only when a still-armed dispatch names this allocation.  Measured
  // 2026-12-01: the unconditional drain was NOT expensive when the ring is
  // empty (13.4 us per free either way), so this narrows a correctness-relevant
  // wait rather than buying throughput; the 265 ms figure from the early probe
  // was a genuinely needed drain, not serialisation.
  if (LggpuBoFreeNeedsDrain(bo))
    DeviceSynchronize();
  NotifyBoFree(bo);
  if (bo->vram_suballoc)
    g_vram_pool.free_slice(bo);
  else
    g_pool.free_ctx(bo);
}

REGISTER_ALLOCATOR(c10::DeviceType::LGGPU, &g_allocator);

} // namespace c10::lggpu
