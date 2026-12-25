// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Shared state, types and declarations for the LG200 lggpu backend.
//
// The backend is split into one TU per family (lggpu_core/ew/mm/prefill/gemv/
// gemv13/bindings/fused.cpp).  They share the pools, image caches and arenas
// declared here; the definition of each global lives in exactly one TU.
//
// Split out of lggpu_backend.cpp on 2026-11-30; only declarations and type
// definitions moved, no logic changed.
//
// Concurrency: single-threaded by contract.  The launcher's shared argument
// page (g_karg_slot), the image/pack caches and the ~20 function-local static
// scratch vectors on the dispatch path are unsynchronised, and the operator
// entries do not take lggpu_kcd_launch_acquire/release.  Concurrent operator
// calls silently corrupt each other instead of failing; see README
// "Concurrency" for the supported model and the way out.
#ifndef LGGPU_TORCH_BACKEND_H
#define LGGPU_TORCH_BACKEND_H

// SPDX-License-Identifier: MIT
// LG200 PyTorch device backend, G1 milestone.
//
// The "OpenReg shape" minimal LGGPU backend, adapted from PyTorch's
// in-tree reference implementation
// (test/cpp_extensions/open_registration_extension/torch_openreg, BSD-3-Clause,
// Copyright (c) Meta Platforms, Inc. and affiliates) and reduced to what G1
// needs: device guard, allocator, 13 minimal aten ops, global CPU fallback.
//
// LG200 specifics:
//   * The device is UMA: the GPU window and host memory are the same physical
//     address space (GTT), so a host allocation is a legal device allocation
//     and device->host "copy" is a memcpy.  That is why the allocator below is
//     aligned malloc and why _copy_from can wrap device pointers as CPU
//     tensors.
//   * A later milestone replaces malloc with the KCD BO pool; the op set and
//     the dispatch keys do not change when that happens.
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/EmptyTensor.h>
#include <ATen/detail/LGGPUHooksInterface.h>
#include <ATen/lggpu/LggpuFallback.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/native/Copy.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorShape.h>
#include <ATen/ops/_local_scalar_dense_cpu_dispatch.h>
#include <ATen/ops/as_strided_cpu_dispatch.h>
#include <ATen/ops/set_cpu_dispatch.h>

#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/DeviceCapability.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/lggpu/LggpuAllocStats.h>
#include <c10/lggpu/LggpuCachingAllocator.h>
#include <c10/lggpu/LggpuConfig.h>
#include <c10/lggpu/LggpuException.h>
#include <c10/lggpu/LggpuGuard.h>
#include <lggpu_rt_cache.hpp>
#include <lggpu_rt_gemm.hpp>
#include <lggpu_rt_gemv.hpp>
#include <lggpu_rt_image.h>
#include <lggpu_rt_pack.h>
#include <c10/util/Exception.h>

// Not <torch/extension.h>: the kernel TUs are compiled into torch_cpu, which
// has no pybind11 on its include path.  Only torch/csrc/lggpu/Module.cpp needs
// the Python bindings, and it includes torch/extension.h itself.
#include <torch/library.h>

#ifdef _OPENMP
// Several family TUs call omp_get_thread_num() directly, so the header has to
// pull in <omp.h> itself rather than rely on the including TU.
#include <omp.h>
#endif

#include <dlfcn.h>
#include <fcntl.h>
#include <malloc.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
// Cleanroom KCD layer (MIT, loonggpu-slop).  Only the BO half is used here:
// allocate a GTT BO, get a GPU VA plus a CPU mapping (UMA), free it again.
// No queue is created and nothing is submitted, so the hang surface of this
// milestone is limited to ACQUIRE_VM (which the layer already retries).
//
// ONLY the C headers belong in this block.  A C++ header included here gives
// every namespace-scope function it declares C linkage, so the extension would
// reference e.g. `SetSyncBeforeHostReadHandler` while libc10.so exports the
// mangled `c10::lggpu::SetSyncBeforeHostReadHandler`.  The link still succeeds
// (undefined symbols are permitted against a shared library) and the extension
// then fails at import time on the board -- 2026-12-07.  c10/lggpu/LggpuGuard.h
// and LggpuAllocStats.h are included above, outside this block.
#include <lggpu_kcd.h>
#include <lggpu_kcd_launch.h>
}

#include <lggpu_rt_sync.hpp>

// Generic host maths lives in ATen/native/cpu/Lsx*.cpp and the call sites below
// name it directly (at::native::lsx_*), so a signature drift is a compile error
// rather than a runtime surprise.
#include <ATen/native/cpu/LoongArchOps.h>

namespace at::native::lggpu {
// ----------------------------------------------------------------
// configuration

// ----------------------------------------------------------------
// configuration Every environment knob this backend reads, resolved once, in
// one place.
//
// Why this exists: the 93 std::getenv calls it replaces were scattered over
// every dispatch path (13 for one knob alone), so nothing could list the
// switches, check a value, or convert it once -- and each call is a linear scan
// of `environ` on paths measured in tens of microseconds
// (work/torch-lg200-code-review-20261130.md section 2.3).  Reading at first use
// keeps the old "the environment is decided before the first op" behaviour, and
// every field names its variable so the set is enumerable from one screen.
inline const c10::lggpu::LggpuConfig& Cfg() {
  return c10::lggpu::GetLggpuConfig();
}

struct KcdSlotRingOps {
  static bool acquire() {
    return true;
  }
  static void release() {}
  static void set_slot(unsigned slot) {
    lggpu_kcd_launch_set_slot(slot);
  }
  static bool wait_slot(unsigned slot) {
    return lggpu_kcd_launch_wait_slot(slot) == 0;
  }
  static bool submit(const lggpu_kcd_launch_spec* spec) {
    return spec != nullptr && lggpu_kcd_launch_submit(spec) == 0;
  }
};

using KcdSlotRingGuard =
    ::lggpu::rt::sync::AsyncRingGuardT<KcdSlotRingOps, LGGPU_KCD_RING_SLOTS>;

// Releases KCD ring slots on scope exit: delegates FIFO tracking, chronological
// slot waits and slot-0 restoration to the shared lggpu_rt_sync.hpp guard.
class SlotRelease {
 public:
  SlotRelease(bool dbl, const bool& has_prev, const int& prev_slot)
      : dbl_(dbl), has_prev_(has_prev), prev_slot_(prev_slot) {
    ring_.acquire();
  }
  ~SlotRelease() {
    if (dbl_ && has_prev_ && prev_slot_ >= 0) {
      ring_.track_armed(static_cast<unsigned>(prev_slot_));
    }
    ring_.release();
  }
  bool submit(unsigned slot, const lggpu_kcd_launch_spec* spec) {
    return ring_.submit_slot(slot, spec);
  }
  bool wait(unsigned slot) {
    return ring_.wait_slot(slot);
  }
  SlotRelease(const SlotRelease&) = delete;
  SlotRelease& operator=(const SlotRelease&) = delete;

 private:
  KcdSlotRingGuard ring_;
  const bool dbl_;
  const bool& has_prev_;
  const int& prev_slot_;
};

inline int LaunchSlotSpec(
    const lggpu_kcd_launch_spec* spec,
    unsigned slot,
    bool submit_only,
    KcdSlotRingGuard* ring = nullptr) {
  if (!submit_only)
    return lggpu_kcd_launch_run(spec);
  if (ring != nullptr)
    return ring->submit_slot(slot, spec) ? 0 : -1;
  KcdSlotRingOps::set_slot(slot);
  return KcdSlotRingOps::submit(spec) ? 0 : -1;
}

// ---------------------------------------------------------------- shared
// constants
constexpr uint32_t kEwWorkgroup = 32; // matches the image's max-items field
constexpr uint32_t kEwLds = 512; // smallest value the working paths use
constexpr uint32_t kGF32MaxClaim = 4096;
constexpr int64_t kMmK = 64; // must match #define K in kernels/mm_i8.cl
constexpr size_t kGemv7PackCap = 2048ull << 20;

// The launcher reads a 100-byte geometry record at the end of the kernarg page
// (kernarg_bytes - 100): 48 = item count (u64), 56/64 = 1, 72 = group count,
// 76/80 = 1, 84 = 1 | (groups << 8), 88 = work-group width, 92/96 = 1.  Twelve
// dispatch paths used to write these ten words by hand; keep the encoding here.
inline void WriteGemm32Record(
    uint8_t* base,
    uint32_t rec,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
  lggpu_rt_write_geom_record(base, rec, items, groups, wg);
}

// out[m][n] += bias[n] over a host-mapped output.  The device arms that write a
// bare product (GEMV, fp32 tile GEMM, the W4 host fallback) all end here, so
// the bias never costs a separate tensor and an add_tensor dispatch.
inline void AddBiasRowsInPlace(
    float* __restrict__ out,
    const float* __restrict__ bias,
    int64_t m,
    int64_t n) {
  if (bias == nullptr)
    return;
  at::native::lsx_add_bias_rows_strided_inplace_f32(out, n, bias, m, n);
}

// ---------------------------------------------------------------- shared state
// The pools, the allocator and the client allocation accounting live in
// c10/lggpu/LggpuCachingAllocator.h and are registered from c10.  The extension
// only installs the drain handler and the two cache-invalidation hooks, and
// keeps these names visible so every call site below is unchanged.
using c10::lggpu::BoCtx;
using c10::lggpu::g_allocator;
using c10::lggpu::g_pool;
using c10::lggpu::g_vram_pool;
using c10::lggpu::KcdPool;
using c10::lggpu::LggpuAllocator;
using c10::lggpu::LggpuBoFreeNeedsDrain;
using c10::lggpu::LggpuReservedBytes;
using c10::lggpu::VramWeightPool;
void InvalidateGemv7PacksForRange(const void* cpu, size_t size, void*);
void ForgetWeightVersionRange(const void* p, size_t size, void*);
void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi);
// Wait for everything the host may not have seen yet: deferred elementwise
// bitmaps, then the dispatch armed on the current slot.  Exported to Python as
// torch.ops.lggpu.synchronize and called by the device guard below.
// Defined in lggpu_core.cpp.  Declared ahead of the allocator because the BO
// deleter has to drain before a freed BO can be handed to the next allocation.
void lggpu_torch_synchronize();
// Gate for host-side UMA access (reading or writing a BO's CPU mapping, or
// wrapping it as a CPU tensor): waits only when async or deferred mode can have
// left a dispatch in flight, so default runs pay one cached bool.
inline void LggpuSyncBeforeHostRead() {
  if (Cfg().defer || Cfg().async || lggpu_kcd_async_mode())
    lggpu_torch_synchronize();
}
// Declared ahead of the allocator: the fallback deleter drops its version
// stamp.
void ForgetWeightVersion(const void* p);
using c10::lggpu::g_alloc_stats;

// The one correct way to ask "is this tensor BO-backed": the context alone does
// not answer it (a raw fallback allocation carries its own pointer there so the
// deleter can run), the deleter does.
inline const BoCtx* BoOf(const at::Tensor& t) {
  return t.storage().data_ptr().cast_context<const BoCtx>(
      &LggpuAllocator::bo_deleter);
}
// Version counter of a tensor, for the caches that key on an address: it is the
// only thing that changes when a weight is rewritten without moving.
inline uint32_t LggpuTensorVersion(const at::Tensor& t) {
  return t.unsafeGetTensorImpl()->version_counter().current_version();
}
// The device guard and the client allocation accounting now live in
// c10/lggpu/ and are included at the top of this header.

struct LggpuHooksInterface final : public ::at::LGGPUHooksInterface {
  void init() const override {}
  // Without this the base default calls FAIL_LGGPUHOOKS_FUNC, so every
  // resize_ that has to grow a storage threw "not implemented".  Same contract
  // as resize_bytes_cpu (aten/src/ATen/native/Resize.cpp:93): refuse a
  // non-resizable storage, preserve the smaller of old/new, and take the new
  // size into the storage.  resize_bytes_nocuda does NOT do the set_nbytes for
  // LGGPU -- the CPU branch does it inside resize_bytes_cpu -- so a hook
  // that only swaps the DataPtr leaves storage.nbytes() at the old value and
  // every later "is this storage big enough" check reads it as too small.
  void resizeLGGPUBytes(const c10::Storage& storage, size_t newsize)
      const override {
    TORCH_CHECK(
        storage.resizable(), "Trying to resize storage that is not resizable");
    c10::DataPtr dptr = g_allocator.allocate(newsize);
    TORCH_CHECK(
        dptr.get() != nullptr || newsize == 0,
        "lggpu: could not grow an LGGPU storage to ",
        newsize,
        " bytes");
    if (newsize > 0 && storage.data() != nullptr) {
      // The old contents sit in a host mapping a dispatch may still be writing;
      // read it only after the queue is drained.
      LggpuSyncBeforeHostRead();
      std::memcpy(
          dptr.get(), storage.data(), std::min(newsize, storage.nbytes()));
    }
    storage.set_data_ptr_noswap(std::move(dptr));
    storage.set_nbytes(newsize);
  }
  bool hasPrimaryContext(::c10::DeviceIndex) const override {
    return true;
  }
  // LG200 has no device RNG: every op that needs randomness runs the CPU kernel
  // on the UMA mapping, so the CPU generator IS the LGGPU generator.  Without
  // these two, torch.accelerator.initial_seed() and get_rng_state() raise
  // "You should register LGGPUHooksInterface ... and implement
  // getDefaultGenerator".
  const at::Generator& getDefaultGenerator(::c10::DeviceIndex) const override {
    return at::detail::getDefaultCPUGenerator();
  }
  at::Generator getNewGenerator(::c10::DeviceIndex) const override {
    return at::detail::createCPUGenerator();
  }
  bool isBuilt() const override {
    return true;
  }
  bool isAvailable() const override {
    return true;
  }
  ::c10::DeviceIndex deviceCount() const override {
    return 1;
  }
  void setCurrentDevice(::c10::DeviceIndex d) const override {
    TORCH_CHECK(d == 0, "LG200 has exactly one device (index 0)");
  }
  ::c10::DeviceIndex getCurrentDevice() const override {
    return 0;
  }
  ::c10::DeviceIndex exchangeDevice(::c10::DeviceIndex d) const override {
    TORCH_CHECK(d == 0, "LG200 has exactly one device (index 0)");
    return 0;
  }
  ::c10::DeviceIndex maybeExchangeDevice(::c10::DeviceIndex) const override {
    return 0;
  }
};
struct MmImage {
  bool loaded = false;
  uint32_t version = 0;
  uint32_t arg_count = 0;
  uint32_t patch_count = 0;
  uint32_t kernarg_bytes = 0;
  uint32_t sgpr = 0;
  uint32_t vgpr = 0;
  uint32_t code_start_word = 0;
  uint32_t insn_bytes = 0;
  uint64_t code_va = 0;
  BoCtx* code_bo = nullptr;
  BoCtx* slot_code_bo[LGGPU_KCD_RING_SLOTS] = {};
  std::vector<uint8_t> raw_bytes;
  // The header (arg records and patch records) stays on the host: the code BO
  // reads only from the instruction area (`prog_va = code_va + code_start_word * 4`).
  std::vector<uint32_t> header;
};
using EwImage = MmImage;
struct EwImageSlot {
  std::string path;
  MmImage img;
};
extern std::vector<EwImageSlot> g_ew_images;
extern MmImage g_mm;
extern MmImage g_w8;

inline lggpu_rt_image_header ToRtImageHeader(const MmImage& img) {
  lggpu_rt_image_header hdr{};
  hdr.version = img.version;
  hdr.arg_count = img.arg_count;
  hdr.patch_count = img.patch_count;
  hdr.kernarg_bytes = img.kernarg_bytes;
  hdr.sgpr = img.sgpr;
  hdr.vgpr = img.vgpr;
  hdr.insn_bytes = img.insn_bytes;
  hdr.code_start_word = img.code_start_word;
  return hdr;
}

inline bool BuildMmKernarg(
    const MmImage& img,
    const uint64_t* args,
    uint32_t n_args,
    uint8_t* out,
    size_t out_bytes,
    uint64_t items,
    uint32_t groups,
    uint32_t wg = 32u) {
  const lggpu_rt_image_header hdr = ToRtImageHeader(img);
  return lggpu_rt_image_build_kernarg(
      img.header.data(),
      &hdr,
      args,
      n_args,
      out,
      out_bytes,
      true,
      items,
      groups,
      wg);
}

struct Fp32TpEntry {
  const float* src = nullptr;
  int64_t k = 0, n = 0;
  std::vector<float> data;
  uint64_t stamp = 0;
};
struct Fp32TpCache {
  std::vector<Fp32TpEntry> entries;
  size_t total_bytes = 0;
  uint64_t clock = 0;
  static constexpr size_t kCapBytes = 256ull << 20;

  const float* get(const float* bp, int64_t k, int64_t n) {
    for (auto& e : entries) {
      if (e.src == bp && e.k == k && e.n == n) {
        e.stamp = ++clock;
        return e.data.data();
      }
    }
    const size_t want =
        static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(float);
    ::lggpu::rt::cache::evict_lru_to_fit(
        entries, total_bytes, kCapBytes, want,
        [](const Fp32TpEntry& e) { return e.stamp; },
        [](const Fp32TpEntry& e) { return e.data.size() * sizeof(float); },
        [](Fp32TpEntry&) {},
        []() {});
    Fp32TpEntry ent;
    ent.src = bp;
    ent.k = k;
    ent.n = n;
    ent.data.resize(static_cast<size_t>(k) * static_cast<size_t>(n));
    at::native::lsx_transpose_f32(bp, ent.data.data(), n, k);
    ent.stamp = ++clock;
    total_bytes += want;
    entries.push_back(std::move(ent));
    return entries.back().data.data();
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    ::lggpu::rt::cache::invalidate_entries(
        entries, total_bytes,
        [](const Fp32TpEntry& e) { return e.data.size() * sizeof(float); },
        [lo, hi](const Fp32TpEntry& e) {
          const uintptr_t p = reinterpret_cast<uintptr_t>(e.src);
          return p >= lo && p < hi;
        },
        [](Fp32TpEntry&) {});
  }
};
extern Fp32TpCache g_fp32_tp_cache;
struct Gemm32Geom {
  uint32_t rows_real = 0, cols = 0, blocks = 0, gmagic = 0, gshift = 0;
  uint32_t groups = 0, items = 0, grid = 0, waves = 1;
};
struct Gemm32Arena {
  MmImage image;
  BoCtx* a[2] = {nullptr, nullptr};
  BoCtx* b[2] = {nullptr, nullptr};
  BoCtx* c[2] = {nullptr, nullptr};
  BoCtx* tickets[2] = {nullptr, nullptr};
  BoCtx* epi[2] = {nullptr, nullptr};
  BoCtx* epi_wb = nullptr;
  size_t a_bytes[2] = {0, 0}, b_bytes[2] = {0, 0}, c_bytes[2] = {0, 0},
         t_bytes[2] = {0, 0}, epi_bytes[2] = {0, 0}, epi_wb_bytes = 0;
};
extern Gemm32Arena g_g32;
using Gemm32BPackEntry = ::lggpu::rt::cache::BTileI8Entry<BoCtx*>;
struct Gemm32BPackCache {
  ::lggpu::rt::cache::BTileI8Cache<BoCtx*> cache;
  static constexpr size_t kCapBytes = 256ull << 20;

  static size_t CapBytes() {
    static const size_t cap = [] {
      const long mb = Cfg().g32_cap_mb;
      return (mb > 0) ? (static_cast<size_t>(mb) << 20) : kCapBytes;
    }();
    return cap;
  }

  static inline void PackBnkI8Tiled(
      const int8_t* __restrict__ w_nk,
      int64_t n_off,
      int64_t nc_real,
      int64_t nc_pad,
      int64_t k_src,
      int64_t k_off,
      int64_t kc,
      int kb_stride,
      int32_t* __restrict__ packed) {
    lggpu_pack_b_nk_i8(
        w_nk, n_off, nc_real, nc_pad, k_src, k_off, kc, kb_stride, packed);
  }

  BoCtx* get(
      const int8_t* w,
      int64_t n_off,
      int64_t nc_real,
      int64_t nc_pad,
      int64_t k_src,
      int64_t k_off,
      int64_t kc,
      int kb_stride,
      const int8_t* cache_key = nullptr) {
    const int8_t* key = (cache_key != nullptr) ? cache_key : w;
    return cache.get_or_insert(
        key,
        n_off,
        nc_real,
        nc_pad,
        k_src,
        k_off,
        kc,
        kb_stride,
        [](size_t) { return CapBytes(); },
        [](size_t want) { return g_pool.alloc(want); },
        [&](BoCtx* bo) {
          PackBnkI8Tiled(
              w,
              n_off,
              nc_real,
              nc_pad,
              k_src,
              k_off,
              kc,
              kb_stride,
              static_cast<int32_t*>(bo->cpu));
        },
        [](Gemm32BPackEntry& e) { g_pool.free_ctx(e.bo); },
        []() {});
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    cache.invalidate_range(
        lo, hi, [](Gemm32BPackEntry& e) { g_pool.free_ctx(e.bo); });
  }
};
extern Gemm32BPackCache g_gemm32_b_cache;
// Same idea for a W4 weight: the int8 B tile the MMA kernel wants is derived
// from the packed uint8 nibbles plus the per-group scales, which is a full pass
// over the weight on the host.  LaunchGemm32PrefillQ4 used to redo it on every
// layer call; the packed bytes are identical to an int8 weight's, so the tile
// is cached under the same key shape plus the scale pointer and group size. The
// per-column chunk scale the epilogue needs comes out of the pack, so it is
// stored with the entry rather than recomputed.
using Gemm32Q4BPackEntry = ::lggpu::rt::cache::BTileQ4Entry<BoCtx*>;
struct Gemm32Q4BPackCache {
  ::lggpu::rt::cache::BTileQ4Cache<BoCtx*> cache;

  static size_t CapBytes() {
    static const size_t cap = [] {
      const long mb = Cfg().q4_b_cache_mb;
      return (mb > 0) ? (static_cast<size_t>(mb) << 20) : 0u;
    }();
    return cap;
  }

  const Gemm32Q4BPackEntry* get(
      const uint8_t* w,
      const float* s,
      int64_t group_size,
      int64_t n_off,
      int64_t nc_real,
      int64_t nc_pad,
      int64_t k_src,
      int64_t k_off,
      int64_t kc,
      int kb_stride) {
    return cache.get_or_insert(
        w,
        s,
        group_size,
        n_off,
        nc_real,
        nc_pad,
        k_src,
        k_off,
        kc,
        kb_stride,
        true,
        true,
        [](size_t) { return CapBytes(); },
        [](size_t want) { return g_pool.alloc(want); },
        [&](BoCtx* bo, float* w_sc_out) {
          lggpu_pack_b_nk_i4_to_i8(
              w,
              s,
              group_size,
              n_off,
              nc_real,
              nc_pad,
              k_src,
              k_off,
              kc,
              kb_stride,
              static_cast<int32_t*>(bo->cpu),
              w_sc_out);
        },
        [](Gemm32Q4BPackEntry& e) { g_pool.free_ctx(e.bo); },
        []() {});
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    cache.invalidate_range(
        lo, hi, [](Gemm32Q4BPackEntry& e) { g_pool.free_ctx(e.bo); });
  }
};
extern Gemm32Q4BPackCache g_gemm32_q4_b_cache;
struct FGemm32Arena {
  std::unordered_map<std::string, MmImage> images;
  BoCtx* a = nullptr;
  BoCtx* b = nullptr;
  BoCtx* c = nullptr;
  BoCtx* tickets = nullptr;
  size_t a_bytes = 0, b_bytes = 0, c_bytes = 0, t_bytes = 0;
};
extern FGemm32Arena g_f32;
// Persistent packed B-tile cache for LaunchFGemm32Ex (zero re-transpose and zero
// B-matrix BO copy across repeated BERT/ViT/encoder forward passes).
using FGemm32BPackEntry = ::lggpu::rt::cache::BTileF32Entry<BoCtx*>;
struct FGemm32BPackCache {
  ::lggpu::rt::cache::BTileF32Cache<BoCtx*> cache;
  static constexpr size_t kCapBytes = 256ull << 20;

  BoCtx* get(
      const float* b_root,
      size_t sub_elems,
      int64_t kc,
      int64_t nc,
      int64_t kmax,
      int64_t n_pad,
      int64_t ldb,
      bool b_trans_nk) {
    return cache.get_or_insert(
        b_root,
        sub_elems,
        kc,
        nc,
        kmax,
        n_pad,
        ldb,
        b_trans_nk,
        kCapBytes,
        [](size_t want) { return g_pool.alloc(want); },
        [&](BoCtx* bo, size_t) {
          float* dst = static_cast<float*>(bo->cpu);
          ::lggpu::rt::gemm::pack_fgemm32_b(
              b_root + sub_elems, kc, nc, n_pad, ldb, b_trans_nk, dst);
          if (kmax > kc) {
            std::memset(
                dst + static_cast<size_t>(kc) * static_cast<size_t>(n_pad),
                0,
                static_cast<size_t>(kmax - kc) * static_cast<size_t>(n_pad) *
                    4u);
          }
        },
        [](FGemm32BPackEntry& e) { g_pool.free_ctx(e.bo); },
        []() {});
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    cache.invalidate_range(
        lo, hi, [](FGemm32BPackEntry& e) { g_pool.free_ctx(e.bo); });
  }
};
extern FGemm32BPackCache g_fg32_b_cache;
struct GemvArena {
  MmImage image;
  BoCtx* w = nullptr;
  BoCtx* x = nullptr;
  BoCtx* s = nullptr;
  BoCtx* y = nullptr;
  // Ticket page for v4: each work-group claims its row segment from a counter
  // cell, so the page must be zeroed before every dispatch (a stale page makes
  // the claims start above the segment count and no group does any work).
  BoCtx* tickets = nullptr;
  size_t t_bytes = 0;
  size_t w_bytes = 0, x_bytes = 0, s_bytes = 0, y_bytes = 0;
  int64_t k = 0;
  // Identity of the resident weight tensor, so a decode loop (same weights
  // every token) does not re-upload them.
  const int8_t* last_w = nullptr;
  int64_t last_n = 0, last_k = 0;
};
extern GemvArena g_gemv;
struct Gemv7Pack {
  const int8_t* w = nullptr;
  int64_t n = 0, k = 0, np = 0, k_tier = 0;
  bool u4 = false;
  BoCtx* bo = nullptr;
  size_t bytes = 0;
  uint64_t stamp = 0;
};
struct Gemv13Pack {
  const uint8_t* w = nullptr;
  const float* s = nullptr;
  int64_t n = 0, k = 0, np = 0, k_tier = 0;
  BoCtx* w_bo = nullptr;
  BoCtx* s_bo = nullptr;
  size_t w_bytes = 0;
  size_t s_bytes = 0;
  uint64_t stamp = 0;
};
struct Gemv7Image {
  std::string path;
  MmImage img;
};
struct Gemv7Arena {
  BoCtx* x = nullptr;
  BoCtx* s = nullptr;
  BoCtx* y = nullptr;
  BoCtx* cnt = nullptr;
  size_t x_bytes = 0, s_bytes = 0, y_bytes = 0, cnt_bytes = 0;
  std::vector<Gemv7Image> images;
  std::vector<Gemv7Pack> packs;
  std::vector<Gemv13Pack> packs_q4;
  std::unordered_map<const uint8_t*, size_t> packs_q4_idx;
  size_t pack_bytes =
      0; // GTT-backed pack cache bytes (counts toward GTT/host wall)
  size_t vram_pack_bytes =
      0; // VRAM-backed pack cache bytes (lives in BIOS 2 GB VRAM)
  uint64_t pack_clock = 0;
};
extern Gemv7Arena g_gemv7;
// FallbackStat / FallbackProfiler / g_fb_prof / format_tensor_shape /
// cpu_fallback live in ATen/lggpu/LggpuFallback.h, included at the top.
struct ConvI8Entry {
  const float* w_src = nullptr;
  int64_t oc = 0;
  int64_t k = 0;
  bool transposed = false;
  std::vector<int8_t> w_i8;
  std::vector<float> w_sc;
  uint64_t last_use = 0;
};
struct ConvI8WeightCache {
  std::mutex mu;
  std::vector<ConvI8Entry> entries;
  size_t total_bytes = 0;
  uint64_t clock = 0;
  static constexpr size_t kMaxBytes = 128ull << 20;

  static size_t entry_bytes(const ConvI8Entry& e) {
    return e.w_i8.size() + e.w_sc.size() * sizeof(float);
  }

  static void drop_i8_child(ConvI8Entry& e) {
    if (!e.w_i8.empty()) {
      const uintptr_t lo = reinterpret_cast<uintptr_t>(e.w_i8.data());
      g_gemm32_b_cache.invalidate_range(lo, lo + e.w_i8.size());
    }
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(mu);
    ::lggpu::rt::cache::invalidate_entries(
        entries, total_bytes, &entry_bytes,
        [lo, hi](const ConvI8Entry& e) {
          const uintptr_t p = reinterpret_cast<uintptr_t>(e.w_src);
          return p >= lo && p < hi;
        },
        &drop_i8_child);
  }

  void make_room(size_t need) {
    ::lggpu::rt::cache::evict_lru_to_fit(
        entries, total_bytes, kMaxBytes, need,
        [](const ConvI8Entry& e) { return e.last_use; },
        &entry_bytes,
        &drop_i8_child,
        []() {});
  }

  const ConvI8Entry* get_or_quantize(
      const float* w_src,
      int64_t oc,
      int64_t k) {
    std::lock_guard<std::mutex> lk(mu);
    ++clock;
    for (auto& e : entries) {
      if (e.w_src == w_src && e.oc == oc && e.k == k && !e.transposed) {
        e.last_use = clock;
        return &e;
      }
    }
    const size_t need = static_cast<size_t>(oc) * static_cast<size_t>(k) +
        static_cast<size_t>(oc) * sizeof(float);
    make_room(need);
    ConvI8Entry e;
    e.w_src = w_src;
    e.oc = oc;
    e.k = k;
    e.transposed = false;
    e.w_i8.resize(static_cast<size_t>(oc) * static_cast<size_t>(k));
    e.w_sc.resize(static_cast<size_t>(oc));
    e.last_use = clock;
    lggpu_quant_rowwise_f32_i8(w_src, e.w_i8.data(), e.w_sc.data(), oc, k);
    total_bytes += need;
    entries.push_back(std::move(e));
    return &entries.back();
  }

  const ConvI8Entry* get_or_quantize_transposed(
      const float* w_src,
      int64_t ic,
      int64_t n_out) {
    std::lock_guard<std::mutex> lk(mu);
    ++clock;
    for (auto& e : entries) {
      if (e.w_src == w_src && e.oc == n_out && e.k == ic && e.transposed) {
        e.last_use = clock;
        return &e;
      }
    }
    const size_t need = static_cast<size_t>(n_out) * static_cast<size_t>(ic) +
        static_cast<size_t>(n_out) * sizeof(float);
    make_room(need);
    std::vector<float> w_nk(
        static_cast<size_t>(n_out) * static_cast<size_t>(ic));
    at::native::lsx_transpose_f32(w_src, w_nk.data(), ic, n_out);
    ConvI8Entry e;
    e.w_src = w_src;
    e.oc = n_out;
    e.k = ic;
    e.transposed = true;
    e.w_i8.resize(static_cast<size_t>(n_out) * static_cast<size_t>(ic));
    e.w_sc.resize(static_cast<size_t>(n_out));
    e.last_use = clock;
    lggpu_quant_rowwise_f32_i8(
        w_nk.data(), e.w_i8.data(), e.w_sc.data(), n_out, ic);
    total_bytes += need;
    entries.push_back(std::move(e));
    return &entries.back();
  }
};
extern ConvI8WeightCache g_conv_i8_cache;
extern std::vector<std::pair<BoCtx*, int64_t>> g_pending;
extern std::unordered_map<const void*, BoCtx> g_inplace;
// The int4 twin of g_inplace: a weight + its scales handed over with
// pack_in_place_() now live in their own BOs in the q4 GEMV layout, so the
// per-token pack cache allocates nothing for that layer.  Two BOs because the
// q4 pack stores the weight planes and the transposed group scales separately.
struct InplaceQ4 {
  BoCtx* w = nullptr;
  BoCtx* s = nullptr;
};
extern std::unordered_map<const void*, InplaceQ4> g_inplace_q4;

// ---------------------------------------------------------------- declarations
void RebuildPacksQ4Idx();
void ReleaseGemvPackBo(BoCtx* v, size_t b);
TORCH_API const std::string& lggpu_kernel_dir();
std::string lggpu_kernel_path(const char* filename);

// Image bytes by name: an explicit override (LGGPU_KERNEL_DIR set, or one of
// the LGGPU_*_IMAGE paths) is read from disk first, everything else comes from
// the table embedded in libtorch_cpu (USE_LGGPU=ON) and falls back to the
// kernel directory. `name_or_path` may be a bare name or a full path; the
// embedded lookup uses its basename. `source` (optional) reports which one
// answered. See lggpu_core.cpp.
const char* lggpu_kernel_source();
bool lggpu_read_kernel_image(
    const char* name_or_path,
    std::vector<uint8_t>* out,
    std::string* source);
void InvalidateGemv7PacksForBo(const BoCtx* bo);
void InvalidateGemv7PacksForRange(const void* cpu, size_t size, void*);
void ForgetWeightVersionRange(const void* p, size_t size, void*);
// Tell the address-keyed weight caches that a weight may have been rewritten in
// place; they drop their entries for this address when the version moved.
void NoteWeightVersion(const void* p, uint32_t ver);
void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi);
TORCH_API void ensure_registered();
bool async_submit_mode();
int launch_submit_or_run(const lggpu_kcd_launch_spec* spec);
bool async_ring_enabled();
at::Tensor empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt);
at::Tensor empty_strided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt);
at::Tensor as_strided(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    std::optional<c10::SymInt> storage_offset);
const at::Tensor& resize_(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    std::optional<at::MemoryFormat> memory_format);
at::Tensor _reshape_alias(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride);
at::Tensor _copy_from(
    const at::Tensor& self,
    const at::Tensor& dst,
    bool non_blocking);
at::Tensor _copy_from_and_resize(const at::Tensor& self, const at::Tensor& dst);
at::Tensor cpu_alias(const at::Tensor& t);
at::Scalar _local_scalar_dense(const at::Tensor& self);
bool _has_compatible_shallow_copy_type(const at::Tensor&, const at::Tensor&);
at::Tensor& set_source_Tensor_(at::Tensor& self, const at::Tensor& source);
at::Tensor& set_source_Storage_(at::Tensor& self, at::Storage source);
at::Tensor& set_source_Storage_storage_offset_(
    at::Tensor& self,
    at::Storage storage,
    int64_t storage_offset,
    c10::IntArrayRef size,
    c10::IntArrayRef stride);
at::Tensor view(const at::Tensor& self, c10::SymIntArrayRef size);
bool LoadEwImage(EwImage& img, const char* path);
const EwImage* EwImageFor(const char* path);
bool LaunchEw(
    const EwImage& img,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t out_va,
    uint32_t items);
TORCH_API int device_flush();
at::Tensor ew_binary(int op, const at::Tensor& self, const at::Tensor& other);
std::optional<at::Tensor> try_binary_tensor(
    int op,
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha);
at::Tensor add_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha);
at::Tensor mul_tensor(const at::Tensor& self, const at::Tensor& other);
at::Tensor sub_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha);
at::Tensor relu_tensor(const at::Tensor& self);
at::Tensor cat_tensor(const at::ITensorListRef& tensors, int64_t dim);
bool LaunchGemvF32B(
    const EwImage& img,
    uint64_t w_va,
    uint64_t x_va,
    uint64_t out_va,
    uint64_t meta_va,
    uint32_t ncol,
    uint32_t klen,
    uint32_t nclaim);
at::Tensor bmm_tensor(const at::Tensor& self, const at::Tensor& mat2);
at::Tensor index_select_tensor(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index);
bool LoadImageSpec(
    const char* path,
    MmImage& img,
    size_t max_bytes,
    uint32_t min_abi,
    uint32_t max_abi,
    bool check_abi4_flag,
    bool allow_code_va_pin,
    bool keep_raw_bytes,
    const char* kind_tag);
bool LoadMmFrom(const char* path, MmImage& img);
BoCtx* MmImageSlotBo(const MmImage& img_in, unsigned slot);
inline void InitBoLaunchSpec(
    lggpu_kcd_launch_spec* spec,
    const MmImage& img,
    const BoCtx* code_bo,
    uint32_t lds,
    const void* ka,
    size_t ka_bytes,
    uint32_t items,
    bool skip_sm_zero = true,
    uint32_t wg = 32u) {
  lggpu_kcd_launch_spec_init(
      spec,
      c10::lggpu::g_pool.drm_fd,
      code_bo->va + static_cast<uint64_t>(img.code_start_word) * 4ull,
      img.sgpr,
      img.vgpr,
      lds,
      ka,
      static_cast<uint32_t>(ka_bytes),
      items,
      wg);
  spec->skip_sm_zero = skip_sm_zero ? 1 : 0;
}
inline bool InitMmSlotLaunchSpec(
    lggpu_kcd_launch_spec* spec,
    const MmImage& img,
    unsigned ring_slot,
    bool use_slot,
    uint32_t lds,
    const void* ka,
    size_t ka_bytes,
    uint32_t items,
    bool skip_sm_zero = true,
    BoCtx** out_code_bo = nullptr,
    uint32_t wg = 32u) {
  BoCtx* code_bo = MmImageSlotBo(img, use_slot ? ring_slot : 0u);
  if (code_bo == nullptr)
    return false;
  if (out_code_bo != nullptr)
    *out_code_bo = code_bo;
  InitBoLaunchSpec(
      spec, img, code_bo, lds, ka, ka_bytes, items, skip_sm_zero, wg);
  return true;
}
inline void PatchGemm32CodeBo(
    const MmImage& img,
    BoCtx* code_bo,
    uint64_t a_va,
    uint64_t b_va) {
  if (!Cfg().no_patch && img.version < 6 && code_bo != nullptr) {
    lggpu_rt_image_patch_ab(
        static_cast<uint32_t*>(code_bo->cpu), code_bo->size, a_va, b_va);
  }
}
bool LaunchMmImage(
    MmImage& img,
    const uint64_t* vas,
    uint32_t nvas,
    int64_t items);
bool LoadMm();
bool LaunchMm(
    int64_t m,
    int64_t n,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t c_va);
bool LoadW8();
bool LaunchW8(
    int64_t m,
    int64_t n,
    uint64_t a_va,
    uint64_t w_va,
    uint64_t c_va,
    uint64_t s_va);
bool LaunchGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a,
    const int8_t* b,
    int32_t* c);
bool LaunchGemm32Prefill(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32);
bool LaunchGemm32PrefillOut(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    const int8_t* b_cache_key = nullptr);
bool LaunchGemm32Conv2d2D(
    const float* inp,
    const int8_t* w_nk,
    const float* w_scale,
    const float* bias,
    float* outp,
    int64_t N,
    int64_t IC,
    int64_t OC,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW);
TORCH_API bool prefill_mma_enabled();
bool LaunchFGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    const float* b,
    float* c,
    int64_t lda);
bool LaunchFGemm32Ex(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    int64_t lda,
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    const float* b_cache_root,
    size_t b_sub_elems,
    float* c,
    const float* bias_row = nullptr);
bool LaunchGemv7BatchAsync(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_base,
    const float* a_base,
    const float* s_base,
    float* o_base,
    uint64_t scale_va = 0,
    uint64_t y_va = 0);
bool device_preferred_fp32_gemm(int64_t m, int64_t k, int64_t n);
bool LaunchGemv1(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va = 0,
    uint64_t y_va = 0);
bool LaunchGemv7(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va = 0,
    uint64_t y_va = 0);
bool device_preferred_gemv1(int64_t n, int64_t k);
at::Tensor mm_tensor(const at::Tensor& self, const at::Tensor& mat2);
at::Tensor addmm_tensor(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha);
at::Tensor weight_int8pack_mm_tensor(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scales);
at::Tensor weight_int8pack_mm_bias_tensor(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias);
bool device_preferred_int8_gemm(int64_t m, int64_t k, int64_t n);
at::Tensor int_mm_tensor(const at::Tensor& self, const at::Tensor& mat2);
bool gemm32_geom(int64_t m, int64_t k, int64_t n, Gemm32Geom* g);
void pack_a(
    const int8_t* a,
    int k_src,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tr_end);
void pack_b(
    const int8_t* b,
    int n,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tc_end);
bool Ensure(Gemm32Arena& g, BoCtx** bo, size_t* have, size_t want);
inline int PickGemm32Kb(int64_t kc) {
  return ::lggpu::rt::gemm::pick_gemm32_kb(kc, Cfg().no_kdepth);
}
MmImage* Gemm32ImageFor(int* io_kb);
TORCH_API void set_prefill_mma_enabled(bool enabled);
// bias folds into the f32 epilogue when one is selected, exactly as the Int8
// path does; out_va (non-zero) lets that epilogue write straight into the
// output BO instead of a staging buffer plus a host copy.  b_cache_ok must be
// false when w_packed/w_scales point at transient buffers rather than the
// weight's own storage: a freed address is reused by the next allocation, and a
// cache keyed on it would return the previous weight's tile.
bool LaunchGemm32PrefillQ4(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* a_f32,
    const uint8_t* w_packed,
    const float* w_scales,
    float* out_f32,
    const float* bias = nullptr,
    uint64_t out_va = 0,
    bool b_cache_ok = true);
bool LaunchGemm32DxQ4(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* dy_f32,
    const uint8_t* w_packed,
    const float* w_scales,
    float* dx_f32);
bool LaunchGemm32DxI8(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* dy_f32,
    const int8_t* w_i8,
    const float* w_scale,
    float* dx_f32);
bool EnsureF(FGemm32Arena& g, BoCtx** bo, size_t* have, size_t want);
bool EnsureG(GemvArena& g, BoCtx** bo, size_t* have, size_t want);
size_t Gemv7PackCap();
TORCH_API size_t gemv7_pack_bytes();
TORCH_API std::tuple<uint64_t, uint64_t, uint64_t, uint64_t> vram_state();
TORCH_API std::tuple<uint64_t, uint64_t, uint64_t> pool_state();
const MmImage* Gemv7ImageFor(const char* path);
BoCtx* Gemv7Packed(
    const int8_t* w,
    int64_t n,
    int64_t k,
    int64_t np,
    int64_t k_tier,
    bool u4,
    bool* hit);
bool EnsureG7(BoCtx** bo, size_t* have, size_t want);
bool Gemv7SlotGeometry(
    int64_t n,
    int64_t k,
    bool use_u4,
    int64_t* out_ktier,
    int64_t* out_npad);
bool LaunchGemv7Slot(
    unsigned ring_slot,
    bool submit_only,
    bool reuse_ws,
    bool skip_ensure,
    size_t x_off_bytes,
    size_t y_off_bytes,
    size_t cnt_off_bytes,
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va = 0,
    uint64_t y_va = 0,
    KcdSlotRingGuard* ring = nullptr);
const Gemv13Pack* Gemv13Packed(
    const uint8_t* w,
    const float* s,
    int64_t n,
    int64_t k,
    int64_t np,
    int64_t k_tier,
    bool* hit);
bool device_preferred_gemv_q4(int64_t n, int64_t k);
void PrepareGemv13XTo(int64_t k, int64_t k_tier, const float* x, float* x_dev);
bool Gemv13SlotGeometry(
    int64_t n,
    int64_t k,
    int64_t* out_ktier,
    int64_t* out_npad);
bool LaunchGemv13Q4Slot(
    unsigned ring_slot,
    bool submit_only,
    bool reuse_x,
    bool skip_ensure,
    size_t x_off_bytes,
    size_t y_off_bytes,
    size_t cnt_off_bytes,
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    uint64_t y_va = 0);
bool LaunchGemv13Q4Core(
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    bool reuse_x,
    uint64_t y_va = 0);
bool LaunchGemv13Q4(
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    uint64_t y_va = 0);
at::Tensor convolution_overrideable_tensor(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups);
TORCH_API std::string probe_kernel(
    const std::string& path,
    int64_t items,
    int64_t lds);
void pack_in_place_tensor(
    const ::at::Tensor& w,
    const std::optional<::at::Tensor>& scales);
::at::Tensor rms_norm_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    double eps);
::at::Tensor layer_norm_fused(
    const ::at::Tensor& x_in,
    const std::optional<::at::Tensor>& w_in,
    const std::optional<::at::Tensor>& b_in,
    double eps);
::at::Tensor gelu_fused(const ::at::Tensor& x_in, bool approximate_tanh);
::at::Tensor swiglu_fused(
    const ::at::Tensor& gate_in,
    const ::at::Tensor& up_in);
::at::Tensor rope_fused(
    const ::at::Tensor& q_in,
    const ::at::Tensor& cos_in,
    const ::at::Tensor& sin_in);
::at::Tensor gqa_attention_fused(
    const ::at::Tensor& q_in,
    const ::at::Tensor& k_in,
    const ::at::Tensor& v_in,
    std::optional<double> scale,
    const std::optional<::at::Tensor>& attn_mask,
    const std::optional<::at::Tensor>& bool_mask,
    bool is_causal);
::at::Tensor gated_delta_net_fused(
    const ::at::Tensor& qkvz_in,
    const ::at::Tensor& ba_in,
    const ::at::Tensor& conv_w_in,
    const ::at::Tensor& dt_bias_in,
    const ::at::Tensor& ssm_a_in,
    const ::at::Tensor& ssm_norm_w_in,
    const ::at::Tensor& conv_state,
    const ::at::Tensor& ssm_state,
    int64_t n_k_heads,
    double eps);
::at::Tensor scaled_dot_product_attention_tensor(
    const ::at::Tensor& query,
    const ::at::Tensor& key,
    const ::at::Tensor& value,
    const std::optional<::at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa);
::at::Tensor weight_int4pack_mm_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    int64_t group_size);
// Same op with an optional per-output-column bias.  The bias is folded into the
// GEMM epilogue (GPU when the f32 epilogue image is selected, host otherwise)
// instead of costing a separate out + bias allocation and add_tensor.
::at::Tensor weight_int4pack_mm_bias_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    const std::optional<::at::Tensor>& bias_in,
    int64_t group_size);
::at::Tensor conv2d_int8pack_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    const std::optional<::at::Tensor>& bias_in,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw);
void SelectTopKSoftmaxRow(
    const float* row,
    int64_t E,
    int64_t top_k,
    bool softmax_before_topk,
    bool norm_topk_prob,
    int64_t* out_idx,
    float* out_w);
std::tuple<::at::Tensor, ::at::Tensor> moe_topk_softmax_fused(
    const ::at::Tensor& logits_in,
    int64_t top_k,
    bool softmax_before_topk,
    bool norm_topk_prob);
::at::Tensor moe_w4_decode_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& logits_in,
    ::at::TensorList in_w,
    ::at::TensorList in_s,
    ::at::TensorList out_w,
    ::at::TensorList out_s,
    int64_t top_k,
    int64_t group_size,
    bool softmax_before_topk,
    bool norm_topk_prob);
::at::Tensor weight_int4pack_dx_fused(
    const ::at::Tensor& grad_out_in,
    const ::at::Tensor& w_packed_in,
    const ::at::Tensor& scales_in,
    int64_t group_size);
::at::Tensor weight_int8pack_dx_fused(
    const ::at::Tensor& grad_out_in,
    const ::at::Tensor& w_i8_in,
    const ::at::Tensor& scale_in);
::at::Tensor weight_int8pack_mm_cpu_fused(
    const ::at::Tensor& x,
    const ::at::Tensor& w_i8,
    const ::at::Tensor& scale);

} // namespace at::native::lggpu

namespace at::lggpu {
at::Tensor upsample_nearest2d_tensor(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w);
at::Tensor& upsample_nearest2d_out_tensor(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    at::Tensor& out);
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_tensor(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps);
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_group_norm_tensor(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps);
at::Tensor& index_copy_inplace(
    at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    const at::Tensor& source);
at::Tensor& index_add_inplace(
    at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    const at::Tensor& source,
    const at::Scalar& alpha);
at::Tensor& index_add_out(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    const at::Tensor& source,
    const at::Scalar& alpha,
    at::Tensor& out);
} // namespace at::lggpu

#endif
