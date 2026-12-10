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
#include <c10/lggpu/kcd/lggpu_kcd.h>
#include <c10/lggpu/kcd/lggpu_kcd_launch.h>
#include <c10/util/Exception.h>

#include <fcntl.h>
#include <malloc.h>
#include <sys/sysinfo.h>
#include <unistd.h>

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

struct BoCtx {
  uint64_t handle = 0;
  uint64_t va = 0;
  uint64_t size = 0;
  void* cpu = nullptr;
  bool vram_suballoc = false;
};

struct C10_API KcdPool {
  std::mutex mu;
  bool tried = false;
  bool ok = false;
  int drm_fd = -1;
  lggpu_kcd_device* dev = nullptr; // the launcher's device, NOT a second one
  uint64_t next_va =
      0x900000000ull; // 36 GiB: above the launcher's fixed windows
  std::string why;
  std::vector<BoCtx*> g_free; // freed BOs kept for reuse (see alloc/free_ctx)
  // VA windows of BOs too large to keep in g_free (which stops at 64 MiB).
  // Without this, every such BO hands its memory back to the driver but LOSES
  // its address, and next_va only moves forward: measured with pool_state(),
  // one 233 MB allocation advanced it 0x900000000 -> 0x90e900000 and a second
  // one to 0x91d200000, i.e. 233 MB of address space burned per use (G7-perf.md
  // 43).  A decoder frees 27-233 MB BOs constantly, which is how the pool
  // walked to 42 GB before an allocation failed with ENOMEM (42.1).  Keeping
  // the windows lets the same address be handed out again.
  std::vector<std::pair<uint64_t, uint64_t>> va_free; // (va, size), first fit
  size_t g_free_bytes = 0; // retained VA in g_free (see FreeListBudget)
  size_t driver_bytes = 0; // total GTT bytes currently mapped with KCD

  // Byte budget for g_free.  Never set => SIZE_MAX => current behaviour
  // exactly. LGGPU_TORCH_FREE_MB=64 makes the pool hand memory back to the
  // driver once the retained set exceeds 64 MiB, which is the prerequisite for
  // a small pack cap to actually relieve pressure (G7-perf.md 36).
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

  bool init_locked() {
    if (tried)
      return ok;
    tried = true;
    if (GetLggpuConfig().bo_disabled) {
      why = "LGGPU_TORCH_BO=0";
      return false;
    }
    drm_fd = open("/dev/dri/renderD128", O_RDWR);
    if (drm_fd < 0) {
      const int err = errno;
      why = "open(/dev/dri/renderD128) failed";
      fprintf(
          stderr,
          "lggpu: WARNING: %s (errno=%d: %s) -- falling back to host malloc "
          "(NO GPU kernels will run!)\n",
          why.c_str(),
          err,
          std::strerror(err));
      return false;
    }
    if (lggpu_kcd_launch_prepare(drm_fd) != 0) {
      // Buffers must be allocated through the same device the queue resolves
      // (lggpu_kcd_internal.h EnsureBo: a second lggpu_kcd_device initialises
      // but its buffers are not the ones the CP sees, and the kernel writes
      // nowhere), so take the launcher's device instead of making our own.
      // Do NOT close the kfd on the failure path: loonggpu_vm_fini can block
      // forever there.  Leaking one fd for the lifetime of the process is the
      // cheap side of that trade.
      const int err = errno;
      why = "lggpu_kcd_launch_prepare failed (no VM)";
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
    ok = true;
    fprintf(
        stderr,
        "lggpu: KCD pool up (gpu_id=%u gpuvm_base=0x%llx)\n",
        dev->gpu_id,
        (unsigned long long)dev->gpuvm_base);
    return true;
  }

  void return_va_locked(uint64_t va, uint64_t size) {
    if (size == 0)
      return;
    size_t idx = 0;
    while (idx < va_free.size() && va_free[idx].first < va) {
      ++idx;
    }
    if (idx > 0 && va_free[idx - 1].first + va_free[idx - 1].second >= va) {
      const uint64_t end =
          std::max(va_free[idx - 1].first + va_free[idx - 1].second, va + size);
      va_free[idx - 1].second = end - va_free[idx - 1].first;
      --idx;
    } else {
      if (va_free.size() >= 4096)
        return;
      va_free.insert(va_free.begin() + static_cast<long>(idx), {va, size});
    }
    while (idx + 1 < va_free.size() &&
           va_free[idx].first + va_free[idx].second >= va_free[idx + 1].first) {
      const uint64_t end = std::max(
          va_free[idx].first + va_free[idx].second,
          va_free[idx + 1].first + va_free[idx + 1].second);
      va_free[idx].second = end - va_free[idx].first;
      va_free.erase(va_free.begin() + static_cast<long>(idx + 1));
    }
    while (!va_free.empty() &&
           va_free.back().first + va_free.back().second == next_va) {
      next_va = va_free.back().first;
      va_free.pop_back();
    }
  }

  BoCtx* alloc(size_t n, bool zero_init = true) {
    std::lock_guard<std::mutex> lock(mu);
    if (!init_locked())
      return nullptr;
    if (n == 0)
      n = 1;
    const uint64_t size = (uint64_t(n) + kAlign - 1) & ~(kAlign - 1);
    // Reuse the best-fitting freed BO in g_free.  Rejecting large mismatches
    // forces fresh alloc+unmap ioctls that hit the kernel's ~118 ms VM-clear
    // fence wait per eviction when FreeListBudget() is tight.
    size_t best_free = g_free.size();
    const uint64_t max_reuse = std::max<uint64_t>(size * 4, 256ull << 10);
    for (size_t i = 0; i < g_free.size(); ++i) {
      if (g_free[i]->size >= size && g_free[i]->size <= max_reuse &&
          (best_free == g_free.size() ||
           g_free[i]->size < g_free[best_free]->size)) {
        best_free = i;
      }
    }
    if (best_free < g_free.size()) {
      BoCtx* reuse = g_free[best_free];
      g_free.erase(g_free.begin() + static_cast<long>(best_free));
      g_free_bytes -= reuse->size;
      if (zero_init)
        std::memset(reuse->cpu, 0, static_cast<size_t>(size));
      return reuse;
    }
    auto try_alloc = [&](uint64_t sz, int& out_rc) -> BoCtx* {
      size_t best_va = va_free.size();
      for (size_t i = 0; i < va_free.size(); ++i) {
        if (va_free[i].second >= sz &&
            (best_va == va_free.size() ||
             va_free[i].second < va_free[best_va].second)) {
          best_va = i;
        }
      }
      out_rc = 0;
      if (best_va < va_free.size()) {
        const uint64_t va = va_free[best_va].first;
        const uint64_t win = va_free[best_va].second;
        va_free.erase(va_free.begin() + static_cast<long>(best_va));
        lggpu_kcd_bo vbo{};
        const int vrc = lggpu_kcd_alloc_gtt(dev, &vbo, va, sz);
        if (vrc == 0) {
          if (win > sz)
            return_va_locked(va + sz, win - sz);
          driver_bytes += static_cast<size_t>(sz);
          if (zero_init)
            std::memset(vbo.cpu, 0, static_cast<size_t>(sz));
          auto* vctx = new BoCtx{vbo.alloc_handle, vbo.gpu_va, sz, vbo.cpu};
          if (GetLggpuConfig().bo_trace) {
            fprintf(
                stderr,
                "lggpu: TORCH_BO va=0x%llx size=%llu (recycled window)\n",
                (unsigned long long)vctx->va,
                (unsigned long long)vctx->size);
          }
          return vctx;
        }
        out_rc = vrc;
        if (vrc == -ENOMEM) {
          return_va_locked(va, win);
        } else if (win > sz) {
          return_va_locked(va + sz, win - sz);
        }
      }
      if (out_rc != -ENOMEM) {
        for (int attempt = 0; attempt < 2; ++attempt) {
          lggpu_kcd_bo bo{};
          uint64_t va = (next_va + kAlign - 1) & ~(kAlign - 1);
          out_rc = lggpu_kcd_alloc_gtt(dev, &bo, va, sz);
          if (out_rc != 0) {
            if (out_rc == -ENOMEM)
              break;
            next_va = va + sz + (64ull << 20);
            continue;
          }
          next_va = va + sz;
          driver_bytes += static_cast<size_t>(sz);
          if (zero_init)
            std::memset(bo.cpu, 0, sz);
          auto* ctx = new BoCtx{bo.alloc_handle, bo.gpu_va, sz, bo.cpu};
          if (GetLggpuConfig().bo_trace) {
            fprintf(
                stderr,
                "lggpu: TORCH_BO va=0x%llx size=%llu handle=%llu cpu=%p\n",
                (unsigned long long)ctx->va,
                (unsigned long long)ctx->size,
                (unsigned long long)ctx->handle,
                ctx->cpu);
          }
          return ctx;
        }
      }
      return nullptr;
    };
    int last_rc = 0;
    if (BoCtx* ctx = try_alloc(size, last_rc)) {
      return ctx;
    }
    // If GTT hit ENOMEM while g_free is still retaining cached BOs, flush
    // cached entries back to the driver and retry once.
    if (last_rc == -ENOMEM && !g_free.empty()) {
      for (BoCtx* victim : g_free) {
        lggpu_kcd_bo vbo{};
        vbo.alloc_handle = victim->handle;
        vbo.gpu_va = victim->va;
        vbo.size = victim->size;
        vbo.cpu = victim->cpu;
        lggpu_kcd_free_unmap(dev, &vbo);
        if (driver_bytes >= static_cast<size_t>(victim->size))
          driver_bytes -= static_cast<size_t>(victim->size);
        return_va_locked(victim->va, victim->size);
        delete victim;
      }
      g_free.clear();
      g_free_bytes = 0;
      if (BoCtx* ctx = try_alloc(size, last_rc)) {
        return ctx;
      }
    }
    // The driver refused both windows and we were throwing the return code
    // away, so a failed allocation could not be told apart from "out of VA" or
    // "out of GTT".  Say it once per process with the rc: that is what answers
    // "why did the 233 MB lm_head pack not fit" (G7-perf.md 42).
    // alloc_ceiling.py shows the pool is happy to hand out 3584 MB in 128 MB
    // steps, so this is not a simple size ceiling.
    static size_t g_alloc_fail = 0;
    ++g_alloc_fail;
    if (g_alloc_fail == 1) {
      fprintf(
          stderr,
          "lggpu: TORCH_BO alloc failed size=%llu rc=%d at va=0x%llx "
          "(first failure; further ones are silent)\n",
          (unsigned long long)size,
          last_rc,
          (unsigned long long)next_va);
    }
    return nullptr;
  }

  void free_ctx(BoCtx* ctx) {
    if (!ctx)
      return;
    std::lock_guard<std::mutex> lock(mu);
    // Keep small buffers for reuse (see alloc); the cap bounds the retained VA.
    // Cached up to 64 MiB: a fresh KCD BO costs ioctls that stall the queue for
    // ~100 ms, and a 1024x1024 int32 output is 4 MiB -- with the old 1 MiB cap
    // every such op paid that stall again (measured: the op took 277 ms while
    // clear+pack+dispatch inside it totalled 7.4 ms).
    if (dev != nullptr && g_free.size() < 64 && ctx->size <= (64u << 20)) {
      g_free.push_back(ctx);
      g_free_bytes += ctx->size;
      // BYTE BUDGET.  Without one this list retains up to 64 x 64 MiB of VA
      // inside the process, so a pack-cache eviction (g_pool.free_ctx) only
      // MOVES the memory: G7-perf.md 35.2 measured that dropping
      // LGGPU_TORCH_PACK_CAP_MB from 1536 to 1024 changed neither the repack
      // count nor the peak RSS, and below 512 it cost 2.8x. With a budget the
      // oldest entries are really returned to the driver, which is what makes a
      // smaller pack cap able to give RAM back.  Default: no budget
      // (unchanged).
      while (g_free_bytes > FreeListBudget() && g_free.size() > 1) {
        BoCtx* victim =
            g_free.front(); /* oldest first: back() kept the newest */
        g_free.erase(g_free.begin());
        g_free_bytes -= victim->size;
        lggpu_kcd_bo vbo{};
        vbo.alloc_handle = victim->handle;
        vbo.gpu_va = victim->va;
        vbo.size = victim->size;
        vbo.cpu = victim->cpu;
        lggpu_kcd_free_unmap(dev, &vbo);
        if (driver_bytes >= static_cast<size_t>(victim->size))
          driver_bytes -= static_cast<size_t>(victim->size);
        return_va_locked(victim->va, victim->size);
        delete victim;
      }
      return;
    }
    lggpu_kcd_bo bo{};
    bo.alloc_handle = ctx->handle;
    bo.gpu_va = ctx->va;
    bo.size = ctx->size;
    bo.cpu = ctx->cpu;
    if (dev)
      lggpu_kcd_free_unmap(dev, &bo);
    if (driver_bytes >= static_cast<size_t>(ctx->size))
      driver_bytes -= static_cast<size_t>(ctx->size);
    return_va_locked(ctx->va, ctx->size);
    delete ctx;
  }

  size_t driver_gtt_bytes() {
    std::lock_guard<std::mutex> lock(mu);
    return driver_bytes;
  }

  // Read-only introspection for the VA question (G7-perf.md 43).  next_va only
  // ever moves forward, and anything above the 64 MiB reuse limit is freed to
  // the driver without its window being recorded anywhere, so this is the
  // number that shows the pool walking out of usable VA rather than running out
  // of memory.
  uint64_t next_va_snapshot() {
    std::lock_guard<std::mutex> lock(mu);
    return next_va;
  }
  size_t free_entries() {
    std::lock_guard<std::mutex> lock(mu);
    return g_free.size();
  }
  size_t free_bytes() {
    std::lock_guard<std::mutex> lock(mu);
    return g_free_bytes;
  }

  // emptyCache(): hand every retained BO back to the driver.  g_free only holds
  // BOs whose DataPtr is already gone, so this cannot pull memory out from
  // under a live tensor; the unmap is the same path free_ctx takes once the
  // byte budget is exceeded.  Returns the bytes released.
  size_t release_free_list() {
    std::lock_guard<std::mutex> lock(mu);
    size_t released = 0;
    for (BoCtx* victim : g_free) {
      lggpu_kcd_bo vbo{};
      vbo.alloc_handle = victim->handle;
      vbo.gpu_va = victim->va;
      vbo.size = victim->size;
      vbo.cpu = victim->cpu;
      if (dev)
        lggpu_kcd_free_unmap(dev, &vbo);
      if (driver_bytes >= static_cast<size_t>(victim->size))
        driver_bytes -= static_cast<size_t>(victim->size);
      return_va_locked(victim->va, victim->size);
      released += static_cast<size_t>(victim->size);
      delete victim;
    }
    g_free.clear();
    g_free_bytes = 0;
    return released;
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

// The extension's address-keyed caches have to hear about a buffer going away.
// They live outside c10, so the allocator calls back through these.
using BoFreeHook = void (*)(const BoCtx*);
using HostFreeHook = void (*)(const void*);
C10_API void SetBoFreeHook(BoFreeHook hook);
C10_API void SetHostFreeHook(HostFreeHook hook);
C10_API void NotifyBoFree(const BoCtx* bo);
C10_API void NotifyHostFree(const void* p);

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
  struct Chunk {
    lggpu_kcd_bo bo{};
    size_t used = 0;
  };
  std::mutex mu;
  std::vector<Chunk> chunks;
  std::vector<BoCtx*> free_slices;
  uint64_t next_va = 0xD00000000ull;
  size_t chunk_bytes_total = 0;
  size_t used_bytes_total = 0;
  bool exhausted = false;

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

  BoCtx* alloc(size_t n) {
    if (!Enabled() || n == 0)
      return nullptr;
    const size_t size = (n + kSubAlign - 1) & ~(kSubAlign - 1);
    const size_t kChunk = ChunkBytes();
    if (size > kChunk)
      return nullptr;

    std::lock_guard<std::mutex> lock(mu);
    // 1. Reuse an evicted VRAM sub-slice of matching or larger size (first
    // fit).
    for (size_t i = 0; i < free_slices.size(); ++i) {
      if (free_slices[i]->size >= size) {
        BoCtx* reuse = free_slices[i];
        free_slices.erase(free_slices.begin() + static_cast<long>(i));
        used_bytes_total += reuse->size;
        return reuse;
      }
    }
    // 2. First-fit across already-open VRAM chunks so small layer weights pack
    //    into leftover space instead of burning extra 256 MiB chunks.
    for (Chunk& c : chunks) {
      if (c.used + size <= c.bo.size) {
        auto* ctx = new BoCtx{};
        ctx->handle = 0;
        ctx->va = c.bo.gpu_va + c.used;
        ctx->size = size;
        ctx->cpu = static_cast<uint8_t*>(c.bo.cpu) + c.used;
        ctx->vram_suballoc = true;
        c.used += size;
        used_bytes_total += size;
        return ctx;
      }
    }
    if (exhausted)
      return nullptr;

    // 3. Open a new 256 MiB-aligned VRAM chunk.  Do NOT memset: VRAM host write
    //    is ~0.7 GB/s and PackGemv7 overwrites every byte of the weight.
    lggpu_kcd_device* dev = g_pool.ensure_dev();
    if (dev == nullptr)
      return nullptr;
    const bool trace = GetLggpuConfig().vram_trace || GetLggpuConfig().bo_trace;

    // Try kChunk first; if the remaining BIOS VRAM is smaller than kChunk but
    // still fits this weight, try halving down to 64 MiB.  The floor is capped
    // by kChunk: with LGGPU_TORCH_VRAM_CHUNK_MB=16/32 every candidate was below
    // 64 MiB, so nothing was ever attempted, last_rc kept its -ENOMEM seed and
    // the pool marked itself exhausted on the first allocation.
    const size_t floor_chunk = kChunk < (64ull << 20) ? kChunk : (64ull << 20);
    size_t try_sizes[3] = {kChunk, kChunk / 2, kChunk / 4};
    int last_rc = -ENOMEM;
    while (next_va + kVaStep <= kVaEnd) {
      const uint64_t va = next_va;
      next_va += kVaStep;
      for (size_t want_chunk : try_sizes) {
        if (want_chunk < size || want_chunk < floor_chunk)
          continue;
        lggpu_kcd_bo bo{};
        last_rc = lggpu_kcd_alloc_vram(dev, &bo, va, want_chunk);
        if (last_rc == 0) {
          if (trace) {
            fprintf(
                stderr,
                "lggpu: VRAM_CHUNK va=0x%llx size=%zu MiB chunks=%zu\n",
                (unsigned long long)bo.gpu_va,
                want_chunk >> 20,
                chunks.size() + 1);
          }
          chunks.push_back(Chunk{bo, size});
          chunk_bytes_total += want_chunk;
          used_bytes_total += size;
          auto* ctx = new BoCtx{};
          ctx->handle = 0;
          ctx->va = bo.gpu_va;
          ctx->size = size;
          ctx->cpu = bo.cpu;
          ctx->vram_suballoc = true;
          return ctx;
        }
        // Only retry smaller chunk size on ENOMEM; on EINVAL/EEXIST skip this
        // VA slot.
        if (last_rc != -ENOMEM)
          break;
      }
      if (last_rc == -ENOMEM) {
        exhausted = true;
        if (trace) {
          fprintf(
              stderr,
              "lggpu: VRAM_POOL exhausted at %zu MiB (%zu chunks, want=%zu B, rc=%d); "
              "remaining packs fall back to GTT\n",
              chunk_bytes_total >> 20,
              chunks.size(),
              size,
              last_rc);
        }
        break;
      }
    }
    return nullptr;
  }

  void free_slice(BoCtx* ctx) {
    if (!ctx)
      return;
    std::lock_guard<std::mutex> lock(mu);
    if (used_bytes_total >= ctx->size)
      used_bytes_total -= ctx->size;
    free_slices.push_back(ctx);
  }

  std::tuple<uint64_t, uint64_t, uint64_t> state() {
    std::lock_guard<std::mutex> lock(mu);
    return {
        static_cast<uint64_t>(chunk_bytes_total),
        static_cast<uint64_t>(used_bytes_total),
        static_cast<uint64_t>(chunks.size())};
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
// weight pool.  Read the pools BEFORE taking g_alloc_stats.mu so the pool lock
// is never held under the stats lock.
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
      if (posix_memalign(&p, 64, n) != 0) {
        TORCH_CHECK(false, "lggpu: posix_memalign(", n, ") failed");
      }
    }
    g_alloc_stats.on_alloc(malloc_usable_size(p), false);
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
    struct sysinfo si{};
    TORCH_CHECK(sysinfo(&si) == 0, "lggpu: sysinfo() failed");
    const size_t unit = si.mem_unit ? static_cast<size_t>(si.mem_unit) : 1;
    return {
        static_cast<size_t>(si.freeram) * unit,
        static_cast<size_t>(si.totalram) * unit};
  }
};
extern C10_API LggpuAllocator g_allocator;

} // namespace c10::lggpu
