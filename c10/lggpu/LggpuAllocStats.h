// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Client-side allocation accounting for the LGGPU c10::DeviceAllocator.
//
// Why it exists: c10::getDeviceAllocator() dynamic_casts the registered
// allocator to c10::DeviceAllocator, so an allocator that derives from plain
// c10::Allocator makes torch.accelerator's whole memory API (memory_stats,
// memory_allocated, memory_reserved, empty_cache, reset_*_stats) die on an
// internal assert instead of answering.
#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>

#include <algorithm>
#include <mutex>

namespace c10::lggpu {

// Only the AGGREGATE slot is filled: LGGPU has one pool, not CUDA's small/large
// split.  requested_bytes stays zero because the fallback path frees through
// malloc_usable_size() and never sees the unrounded request, so only the usable
// size can be accounted symmetrically.
struct LggpuAllocStats {
  std::mutex mu;
  c10::CachingAllocator::Stat allocation; // client allocation requests
  c10::CachingAllocator::Stat active; // live client allocations
  c10::CachingAllocator::Stat segment; // live device (BO) allocations
  c10::CachingAllocator::Stat allocated_bytes; // usable bytes handed to client
  int64_t reserved_peak = 0;
  int64_t num_device_alloc = 0;
  int64_t num_device_free = 0;

  void on_alloc(size_t usable, bool device_backed) {
    std::lock_guard<std::mutex> lock(mu);
    allocation.increase(1);
    active.increase(1);
    allocated_bytes.increase(usable);
    if (device_backed) {
      segment.increase(1);
      ++num_device_alloc;
    }
  }

  void on_free(size_t usable, bool device_backed) {
    std::lock_guard<std::mutex> lock(mu);
    allocation.decrease(1);
    active.decrease(1);
    allocated_bytes.decrease(usable);
    if (device_backed) {
      segment.decrease(1);
      ++num_device_free;
    }
  }

  void reset_accumulated() {
    std::lock_guard<std::mutex> lock(mu);
    allocation.reset_accumulated();
    active.reset_accumulated();
    segment.reset_accumulated();
    allocated_bytes.reset_accumulated();
    num_device_alloc = 0;
    num_device_free = 0;
  }

  // reserved_now is what the pools report right now; the caller must read it
  // BEFORE taking mu so the pool lock is never held under the stats lock.
  void reset_peak(int64_t reserved_now) {
    std::lock_guard<std::mutex> lock(mu);
    allocation.reset_peak();
    active.reset_peak();
    segment.reset_peak();
    allocated_bytes.reset_peak();
    reserved_peak = reserved_now;
  }

  c10::CachingDeviceAllocator::DeviceStats snapshot(int64_t reserved_now) {
    c10::CachingDeviceAllocator::DeviceStats stats;
    std::lock_guard<std::mutex> lock(mu);
    // Index 0 is StatType::AGGREGATE, which memory_stats() reads as "all".
    stats.allocation[0] = allocation;
    stats.active[0] = active;
    stats.segment[0] = segment;
    stats.allocated_bytes[0] = allocated_bytes;
    stats.active_bytes[0] = allocated_bytes;
    reserved_peak = std::max(reserved_peak, reserved_now);
    stats.reserved_bytes[0].current = reserved_now;
    stats.reserved_bytes[0].peak = reserved_peak;
    stats.num_device_alloc = num_device_alloc;
    stats.num_device_free = num_device_free;
    return stats;
  }
};

// One object, defined in c10/lggpu/alloc/LggpuCachingAllocator.cpp and
// exported.  An inline variable would give libc10 and the backend extension a
// private copy each (c10 builds with -fvisibility=hidden), so a pack_in_place_
// BO accounted from the extension would never show up in memory_stats().
extern C10_API LggpuAllocStats g_alloc_stats;

} // namespace c10::lggpu
