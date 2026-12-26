// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// c10 adapter for the shared per-client memory accounting in lggpu-rt.
//
// Why it exists: c10::getDeviceAllocator() dynamic_casts the registered
// allocator to c10::DeviceAllocator, so an allocator that derives from plain
// c10::Allocator makes torch.accelerator's whole memory API (memory_stats,
// memory_allocated, memory_reserved, empty_cache, reset_*_stats) die on an
// internal assert instead of answering.  The counters and their lock live in
// lggpu_rt::MemStats (the runtime's inline C++ form); this header only maps a
// runtime snapshot into the c10 DeviceStats arrays.
#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <lggpu_rt_mem.hpp>

#include <cstdint>

namespace c10::lggpu {

// Only the AGGREGATE slot is filled: LGGPU has one pool, not CUDA's small/large
// split.  requested_bytes stays zero because the fallback path frees through
// the shared host allocator's usable-size query and never sees the unrounded
// request, so only the usable size can be accounted symmetrically.
struct LggpuAllocStats {
  lggpu_rt::MemStats stats;

  void on_alloc(size_t usable, bool device_backed) {
    stats.on_alloc(usable, device_backed);
  }

  void on_free(size_t usable, bool device_backed) {
    stats.on_free(usable, device_backed);
  }

  void reset_accumulated() {
    stats.reset_accumulated();
  }

  // reserved_now is what the pools report right now; the caller must read it
  // BEFORE taking this snapshot so the pool lock is never held under the stats
  // lock.
  void reset_peak(int64_t reserved_now) {
    stats.reset_peak(reserved_now);
  }

  c10::CachingDeviceAllocator::DeviceStats snapshot(int64_t reserved_now) {
    lggpu_rt_mem_stats_view view{};
    stats.snapshot(reserved_now, &view);

    auto assign = [](c10::CachingAllocator::Stat& dst,
                     const lggpu_rt_mem_stat& src) {
      dst.current = src.current;
      dst.peak = src.peak;
      dst.allocated = src.allocated;
      dst.freed = src.freed;
    };
    c10::CachingDeviceAllocator::DeviceStats out;
    // Index 0 is StatType::AGGREGATE, which memory_stats() reads as "all".
    assign(out.allocation[0], view.allocation);
    assign(out.active[0], view.active);
    assign(out.segment[0], view.segment);
    assign(out.allocated_bytes[0], view.allocated_bytes);
    assign(out.active_bytes[0], view.allocated_bytes);
    out.reserved_bytes[0].current = view.reserved_bytes;
    out.reserved_bytes[0].peak = view.reserved_peak;
    out.num_device_alloc = view.num_device_alloc;
    out.num_device_free = view.num_device_free;
    return out;
  }
};

// One object, defined in c10/lggpu/alloc/LggpuCachingAllocator.cpp and
// exported.  An inline variable would give libc10 and the backend extension a
// private copy each (c10 builds with -fvisibility=hidden), so a pack_in_place_
// BO accounted from the extension would never show up in memory_stats().
extern C10_API LggpuAllocStats g_alloc_stats;

} // namespace c10::lggpu
