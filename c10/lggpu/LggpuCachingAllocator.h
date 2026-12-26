// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// The LGGPU device allocator and the KCD buffer pools behind it.
//
// Why it lives in c10: c10::getDeviceAllocator() dynamic_casts the registered
// allocator to c10::DeviceAllocator, and every tensor allocation on
// DeviceType::LGGPU plus torch.accelerator's memory API has to work from libc10
// alone.  The backend extension only installs the drain handler and the two
// cache-invalidation hooks below.
#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/lggpu/LggpuAllocStats.h>
#include <c10/lggpu/LggpuConfig.h>
#include <c10/lggpu/LggpuRuntime.h>
#include <lggpu_rt_cache.h>
#include <lggpu_rt_host.h>
#include <lggpu_rt_pool.h>
#include <lggpu_kcd.h>
#include <lggpu_kcd_launch.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace c10::lggpu {

// Per-BO metadata kept behind DataPtr's context pointer; shared with
// lggpu-rt (`lggpu_rt_pool_bo`).
using BoCtx = lggpu_rt_pool_bo;

inline void FillPoolBo(
    lggpu_rt_pool_bo* out_bo,
    const lggpu_kcd_bo& bo,
    uint64_t size,
    int kind) {
  out_bo->va = bo.gpu_va;
  out_bo->cpu = bo.cpu;
  out_bo->size = size;
  out_bo->handle = bo.alloc_handle;
  out_bo->kind = kind;
  out_bo->suballoc = false;
}

struct C10_API KcdPool {
  std::mutex mu;
  bool tried = false;
  bool ok = false;
  int drm_fd = -1;
  lggpu_kcd_device* dev = nullptr; // the launcher's device, NOT a second one
  lggpu_rt_gtt_pool* pool = nullptr;
  uint64_t next_va =
      0x900000000ull; // 36 GiB: above the launcher's fixed windows
  std::string why;

  static size_t FreeListBudget() {
    static const size_t cached = [] {
      const long mb = GetLggpuConfig().free_mb;
      if (mb > 0) {
        fprintf(stderr, "lggpu: free-list budget set to %ld MiB\n", mb);
        return static_cast<size_t>(mb) << 20;
      }
      return SIZE_MAX;
    }();
    return cached;
  }

  static constexpr uint64_t kAlign =
      0x4000ull; // driver requires 16 KiB alignment

  static int alloc_gtt_cb(
      void* user_data,
      uint64_t va,
      uint64_t size,
      lggpu_rt_pool_bo* out_bo) {
    auto* self = static_cast<KcdPool*>(user_data);
    lggpu_kcd_bo bo{};
    const int rc = lggpu_kcd_alloc_gtt(self->dev, &bo, va, size);
    if (rc != 0)
      return rc;
    FillPoolBo(out_bo, bo, size, LGGPU_RT_POOL_MEM_GTT);
    if (GetLggpuConfig().bo_trace) {
      fprintf(
          stderr,
          "lggpu: TORCH_BO va=0x%llx size=%llu handle=%llu cpu=%p\n",
          (unsigned long long)out_bo->va,
          (unsigned long long)out_bo->size,
          (unsigned long long)out_bo->handle,
          out_bo->cpu);
    }
    return 0;
  }

  static int free_gtt_cb(void* user_data, const lggpu_rt_pool_bo* bo) {
    auto* self = static_cast<KcdPool*>(user_data);
    if (self->dev == nullptr || bo == nullptr)
      return 0;
    lggpu_kcd_bo kbo{};
    kbo.alloc_handle = bo->handle;
    kbo.gpu_va = bo->va;
    kbo.size = bo->size;
    kbo.cpu = bo->cpu;
    return lggpu_kcd_free_unmap(self->dev, &kbo);
  }

  bool init_locked() {
    if (tried)
      return ok;
    tried = true;
    if (GetLggpuConfig().bo_disabled) {
      why = "LGGPU_TORCH_BO=0";
      return false;
    }
    int err = 0;
    drm_fd = lggpu_kcd_launch_open_node("/dev/dri/renderD128", 0, &err);
    if (drm_fd < 0) {
      // Buffers must be allocated through the same device the queue resolves
      // (lggpu_kcd_internal.h EnsureBo: a second lggpu_kcd_device initialises
      // but its buffers are not the ones the CP sees, and the kernel writes
      // nowhere), so take the launcher's device instead of making our own.
      // lggpu_kcd_launch_open_node deliberately keeps any fd whose prepare()
      // failed open until process exit so loonggpu_vm_fini cannot block live.
      why = "lggpu_kcd_launch_open_node failed (no VM)";
      fprintf(
          stderr,
          "lggpu: WARNING: %s (errno=%d: %s) -- falling back to host malloc "
          "(NO GPU kernels will run!)\n",
          why.c_str(),
          err,
          std::strerror(err));
      return false;
    }
    dev = lggpu_kcd_launch_device();
    if (dev == nullptr) {
      why = "lggpu_kcd_launch_device() returned null";
      fprintf(
          stderr,
          "lggpu: WARNING: %s -- falling back to host malloc "
          "(NO GPU kernels will run!)\n",
          why.c_str());
      return false;
    }
    lggpu_rt_gtt_pool_config cfg{};
    cfg.start_va = next_va;
    cfg.align = kAlign;
    cfg.max_keep_bo = 64u << 20;
    cfg.max_free_entries = 64u;
    cfg.free_list_budget = FreeListBudget();
    cfg.gap_skip_bytes = 64ull << 20;
    const lggpu_rt_pool_ops ops{this, &alloc_gtt_cb, &free_gtt_cb};
    pool = lggpu_rt_gtt_pool_create(&cfg, &ops);
    if (pool == nullptr) {
      why = "lggpu_rt_gtt_pool_create failed";
      return false;
    }
    ok = true;
    fprintf(
        stderr,
        "lggpu: KCD pool up (gpu_id=%u gpuvm_base=0x%llx)\n",
        dev->gpu_id,
        (unsigned long long)dev->gpuvm_base);
    return true;
  }

  lggpu_rt_gtt_pool* ensure_pool() {
    std::lock_guard<std::mutex> lock(mu);
    return init_locked() ? pool : nullptr;
  }

  lggpu_rt_gtt_pool* pool_snapshot() {
    std::lock_guard<std::mutex> lock(mu);
    return pool;
  }

  BoCtx* alloc(size_t n, bool zero_init = true) {
    lggpu_rt_gtt_pool* p = ensure_pool();
    return p ? lggpu_rt_gtt_pool_alloc(p, n, zero_init) : nullptr;
  }

  void free_ctx(BoCtx* ctx) {
    if (!ctx)
      return;
    lggpu_rt_gtt_pool_free(pool_snapshot(), ctx);
  }

  size_t driver_gtt_bytes() {
    lggpu_rt_gtt_stats st{};
    lggpu_rt_gtt_pool_stats(pool_snapshot(), &st);
    return static_cast<size_t>(st.driver_bytes);
  }

  void set_next_va(uint64_t va) {
    std::lock_guard<std::mutex> lock(mu);
    next_va = va;
    if (pool != nullptr)
      lggpu_rt_gtt_pool_set_next_va(pool, va);
  }

  // Read-only introspection for the VA question (G7-perf.md 43).
  uint64_t next_va_snapshot() {
    lggpu_rt_gtt_pool* p = nullptr;
    uint64_t fallback = 0;
    {
      std::lock_guard<std::mutex> lock(mu);
      p = pool;
      fallback = next_va;
    }
    if (p == nullptr)
      return fallback;
    lggpu_rt_gtt_stats st{};
    lggpu_rt_gtt_pool_stats(p, &st);
    return st.next_va;
  }
  size_t free_entries() {
    lggpu_rt_gtt_stats st{};
    lggpu_rt_gtt_pool_stats(pool_snapshot(), &st);
    return st.free_entries;
  }
  size_t free_bytes() {
    lggpu_rt_gtt_stats st{};
    lggpu_rt_gtt_pool_stats(pool_snapshot(), &st);
    return static_cast<size_t>(st.free_bytes);
  }

  // emptyCache(): hand every retained BO back to the driver.
  size_t release_free_list() {
    return lggpu_rt_gtt_pool_release_free_list(pool_snapshot());
  }

  lggpu_kcd_device* ensure_dev() {
    std::lock_guard<std::mutex> lock(mu);
    return init_locked() ? dev : nullptr;
  }

  bool is_live() {
    std::lock_guard<std::mutex> lock(mu);
    return init_locked();
  }
};
extern C10_API KcdPool g_pool;

// The extension's address-keyed caches register through the shared range
// invalidation protocol; the allocator announces frees here.
C10_API void NotifyBoFree(const BoCtx* bo);
C10_API void NotifyHostFree(const void* p, size_t size);

// Dedicated 256 MiB-aligned VRAM chunk sub-allocator for read-mostly GEMV
// packed weights (G8).  Why a separate pool instead of switching KcdPool to
// VRAM:
//   1. The driver requires 256 MiB VA alignment for VRAM BOs
//   (work/lggpu-va-map.md
//      §2b: 144/1024 slots accepted, all 256 MiB aligned; GTT has no such
//      rule).
//   2. VRAM CPU mappings are write-combined (~0.7 GB/s host write), so dynamic
//      tensors and fallback buffers stay in GTT; only write-once, GPU-streamed
//      packed weights go here, where GPU read bandwidth is 14.4 GB/s vs GTT's
//      8.5 GB/s (work/llm15b-ops.md §93) and where offloading ~1.47 GiB frees
//      the same amount of GTT/system RAM.
//
// Controlled by LGGPU_TORCH_GEMV_VRAM (default "1"; set "0" for GTT A/B).
// VA range 0xD00000000..0xF00000000 (52..60 GiB, 32 aligned 256 MiB slots):
// strictly above KcdPool GTT (0x900000000..) and below the 64 GiB driver limit.
struct C10_API VramWeightPool {
  std::mutex mu;
  lggpu_kcd_device* dev = nullptr;
  lggpu_rt_vram_pool* pool = nullptr;

  static constexpr uint64_t kVaEnd = 0xF00000000ull;
  static constexpr uint64_t kVaStep = 256ull << 20; // 256 MiB VRAM alignment
  static constexpr size_t kSubAlign = 4096; // page + 128 B cache-line aligned

  static bool Enabled() {
    return GetLggpuConfig().gemv_vram;
  }

  static size_t ChunkBytes() {
    static const size_t cached = [] {
      const long mb = GetLggpuConfig().vram_chunk_mb;
      return (mb >= 16 && mb <= 256) ? (static_cast<size_t>(mb) << 20)
                                     : (256ull << 20);
    }();
    return cached;
  }

  static int alloc_vram_cb(
      void* user_data,
      uint64_t va,
      uint64_t size,
      lggpu_rt_pool_bo* out_bo) {
    auto* self = static_cast<VramWeightPool*>(user_data);
    lggpu_kcd_bo bo{};
    const int rc = lggpu_kcd_alloc_vram(self->dev, &bo, va, size);
    if (rc != 0)
      return rc;
    FillPoolBo(
        out_bo, bo, bo.size != 0 ? bo.size : size, LGGPU_RT_POOL_MEM_VRAM);
    return 0;
  }

  lggpu_rt_vram_pool* ensure_pool() {
    std::lock_guard<std::mutex> lock(mu);
    if (pool != nullptr)
      return pool;
    dev = g_pool.ensure_dev();
    if (dev == nullptr)
      return nullptr;
    lggpu_rt_vram_pool_config cfg{};
    cfg.start_va = 0xD00000000ull;
    cfg.end_va = kVaEnd;
    cfg.va_step = kVaStep;
    cfg.sub_align = kSubAlign;
    cfg.chunk_bytes = ChunkBytes();
    cfg.enabled = Enabled();
    cfg.trace = GetLggpuConfig().vram_trace || GetLggpuConfig().bo_trace;
    const lggpu_rt_pool_ops ops{this, &alloc_vram_cb, nullptr};
    pool = lggpu_rt_vram_pool_create(&cfg, &ops);
    return pool;
  }

  lggpu_rt_vram_pool* pool_snapshot() {
    std::lock_guard<std::mutex> lock(mu);
    return pool;
  }

  BoCtx* alloc(size_t n) {
    if (!Enabled() || n == 0)
      return nullptr;
    lggpu_rt_vram_pool* p = ensure_pool();
    return p ? lggpu_rt_vram_pool_alloc(p, n) : nullptr;
  }

  void free_slice(BoCtx* ctx) {
    if (!ctx)
      return;
    lggpu_rt_vram_pool_free_slice(pool_snapshot(), ctx);
  }

  std::tuple<uint64_t, uint64_t, uint64_t> state() {
    lggpu_rt_vram_stats st{};
    lggpu_rt_vram_pool_stats(pool_snapshot(), &st);
    return {
        static_cast<uint64_t>(st.chunk_bytes),
        static_cast<uint64_t>(st.used_bytes),
        static_cast<uint64_t>(st.chunks)};
  }
};
extern C10_API VramWeightPool g_vram_pool;

// Narrower gate for a dying BO: under async the queue only has to be drained if
// some still-armed dispatch actually names this allocation, which is what its
// argument pages answer.  Deferred elementwise bitmaps arm no slot of their
// own, so they keep the unconditional drain.
inline bool LggpuBoFreeNeedsDrain(const BoCtx* bo) {
  if (bo == nullptr)
    return false;
  if (GetLggpuConfig().defer)
    return true;
  if (!(GetLggpuConfig().async || lggpu_kcd_async_mode()))
    return false;
  const uint64_t va = bo->va, cpu = reinterpret_cast<uint64_t>(bo->cpu);
  const uint64_t n = static_cast<uint64_t>(bo->size);
  return lggpu_kcd_launch_bo_in_flight(va, va + n) != 0 ||
      lggpu_kcd_launch_bo_in_flight(cpu, cpu + n) != 0;
}

// Bytes this backend currently holds from the driver: KCD GTT plus the VRAM
// weight pool.  Read the pools BEFORE calling g_alloc_stats so the pool lock is
// never held under the stats lock.
C10_API int64_t LggpuReservedBytes();

struct C10_API LggpuAllocator final : c10::DeviceAllocator {
  c10::DataPtr allocate(size_t n) override {
    const c10::Device dev_pe(c10::DeviceType::LGGPU, 0);
    if (BoCtx* ctx = g_pool.alloc(n, false)) {
      g_alloc_stats.on_alloc(static_cast<size_t>(ctx->size), true);
      return {ctx->cpu, ctx, &LggpuAllocator::bo_deleter, dev_pe};
    }
    void* p = nullptr;
    if (n > 0) {
      p = lggpu_rt_host_alloc(n, LGGPU_RT_HOST_DEFAULT_ALIGNMENT);
      if (p == nullptr) {
        TORCH_CHECK(false, "lggpu: host fallback allocation(", n, ") failed");
      }
    }
    g_alloc_stats.on_alloc(lggpu_rt_host_usable_size(p), false);
    // The context is the allocation itself: c10's UniqueVoidPtr only calls a
    // deleter when the context is non-null, so the null context this used to
    // return leaked every fallback allocation (LGGPU_TORCH_BO=0, or a KCD BO
    // that ran out).  The context is no longer how a BO is recognised --
    // BoOf() matches on the deleter.
    return {p, p, &LggpuAllocator::deleter, dev_pe};
  }
  void copy_data(void* dest, const void* src, size_t count) const override {
    std::memcpy(dest, src, count);
  }
  // Both deleters are defined in LggpuCachingAllocator.cpp, not here: BoOf()
  // identifies a BO by comparing the deleter pointer, so an inline definition
  // would give libc10 and the backend extension two weak copies with two
  // addresses and every tensor would stop looking BO-backed.
  static void deleter(void* p);
  static void bo_deleter(void* ctx);

  // ---- c10::DeviceAllocator ----
  bool initialized() override {
    // The allocator is registered from c10 when libc10 loads; there is no lazy
    // device init to wait for, so this is true even with no KCD VM.
    return true;
  }
  void emptyCache(c10::MempoolId_t /*mempool_id*/ = {0, 0}) override {
    // A dispatch may still be writing a BO that was freed into the list, so
    // drain before handing anything back.
    DeviceSynchronize();
    g_pool.release_free_list();
  }
  void recordStream(const c10::DataPtr&, c10::Stream) override {
    // One stream: bo_deleter already drains when a still-armed dispatch names
    // the allocation, which is the guarantee recordStream gives CUDA.
  }
  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
      c10::DeviceIndex) override {
    const int64_t reserved = LggpuReservedBytes();
    return g_alloc_stats.snapshot(reserved);
  }
  void resetAccumulatedStats(c10::DeviceIndex) override {
    g_alloc_stats.reset_accumulated();
  }
  void resetPeakStats(c10::DeviceIndex) override {
    const int64_t reserved = LggpuReservedBytes();
    g_alloc_stats.reset_peak(reserved);
  }
  std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex) override {
    // LG200 is UMA: a device allocation is host memory the driver maps into the
    // GPU window, so the ceiling a caller can still reach is system RAM, not a
    // separate device heap.  What THIS backend already holds from the driver is
    // gtt_bytes()/vram_state(), and it is reported by memory_stats() as
    // reserved_bytes.
    size_t free_ram = 0;
    size_t total_ram = 0;
    TORCH_CHECK(
        lggpu_rt_host_ram_info(&free_ram, &total_ram),
        "lggpu: sysinfo() failed");
    return {free_ram, total_ram};
  }
};
extern C10_API LggpuAllocator g_allocator;

} // namespace c10::lggpu
