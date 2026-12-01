// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 torch_lggpu backend: core_setup.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include "lggpu_backend.h"

namespace at::native::lggpu {

// ---------------------------------------------------------------- device guard

// Resolve LG200 kernel image directory dynamically so the wheel works from ANY
// site-packages / venv path on any machine without hardcoded paths:
//   1. $LGGPU_KERNEL_DIR (explicit user override)
//   2. <dir of _C.so>/kernels (bundled inside wheel:
//   site-packages/torch_lggpu/kernels/)
//   3. <dir of _C.so>/../kernels (workspace layout: pkg/torch_lggpu/_C.so ->
//   pkg/kernels/)
//   4. $HOME/pkg/kernels (dev layout fallback)
const std::string& lggpu_kernel_dir() {
  static const std::string dir = []() -> std::string {
    if (Cfg().kernel_dir != nullptr && Cfg().kernel_dir[0] != '\0') {
      return Cfg().kernel_dir;
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&lggpu_kernel_dir), &info) != 0 &&
        info.dli_fname != nullptr) {
      std::string so(info.dli_fname);
      const size_t slash = so.rfind('/');
      if (slash != std::string::npos) {
        const std::string base = so.substr(0, slash);
        const std::string bundled = base + "/kernels";
        if (access((bundled + "/gemm32_1024.lgb").c_str(), R_OK) == 0)
          return bundled;
        const std::string sibling = base + "/../kernels";
        if (access((sibling + "/gemm32_1024.lgb").c_str(), R_OK) == 0)
          return sibling;
      }
    }
    if (const char* home = std::getenv("HOME");
        home != nullptr && home[0] != '\0') {
      return std::string(home) + "/pkg/kernels";
    }
    return "/usr/local/share/torch_lggpu/kernels";
  }();
  return dir;
}

std::string lggpu_kernel_path(const char* filename) {
  return lggpu_kernel_dir() + "/" + filename;
}

// ---------------------------------------------------------------- allocator
// Two backings, selected by LGGPU_TORCH_BO (default "1"):
//   KCD GTT BO  -- real device memory: the kernel owns the pages, we get a GPU
//                  VA and a CPU mapping through the render node (UMA), so the
//                  same bytes are visible to both sides.  This is the path a
//                  future kernel will read.
//   malloc      -- fallback when /dev/kcd cannot give us a VM (another process
//                  may hold it); still UMA-correct on this device.

KcdPool g_pool;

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

VramWeightPool g_vram_pool;

// Bitmaps kept by the deferred (batched) submit mode: submit N ops, then
// collect them all with _C.device_flush().  Used to measure whether the ~100 ms
// start-up latency of a dispatch is per dispatch or per batch.
std::vector<std::pair<BoCtx*, int64_t>> g_pending;

void InvalidateGemv7PacksForBo(const BoCtx* bo);
void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi);

LggpuAllocator g_allocator;

void ensure_registered() {
  static std::once_flag once;
  std::call_once(once, [] {
    c10::SetAllocator(c10::DeviceType::PrivateUse1, &g_allocator);
    if (!::at::isPrivateUse1HooksRegistered()) {
      ::at::RegisterPrivateUse1HooksInterface(new LggpuHooksInterface());
    }
  });
}

// LGGPU_TORCH_ASYNC=1 makes device ops submit without waiting; the caller then
// collects with _C.device_sync().  This exists to answer one question with a
// measurement: is the ~100 ms floor paid per *wait* (ring drain) or per
// submit?  If it is per wait, N submits + one wait must cost about one drain.
bool async_submit_mode() {
  return Cfg().async;
}

void lggpu_torch_synchronize() {
  /* Deferred elementwise bitmaps first: those dispatches never armed a slot of
   * their own, so the launch wait below cannot cover them. */
  const int pending = device_flush();
  TORCH_CHECK(
      pending == 0,
      "torch_lggpu: ",
      pending,
      " deferred dispatch(es) did not complete");
  const int rc = lggpu_kcd_launch_sync();
  TORCH_CHECK(rc == 0, "torch_lggpu: synchronize failed (", rc, ")");
}

int launch_submit_or_run(const lggpu_kcd_launch_spec* spec) {
  // Which kernarg slot the launch uses.  ABI 5 images are compiled against the
  // address of slot 0 and are patched per slot; ABI 6 images read the page out
  // of s6:s7, so one unpatched image serves all eight.  This override exists so
  // that property can be measured from torch on a slot other than zero.
  const long slot = Cfg().slot;
  if (slot >= 0 && slot < LGGPU_KCD_RING_SLOTS)
    lggpu_kcd_launch_set_slot(static_cast<unsigned>(slot));
  return async_submit_mode() ? lggpu_kcd_launch_submit(spec)
                             : lggpu_kcd_launch_run(spec);
}

bool async_ring_enabled() {
  return Cfg().async_ring;
}

// ---------------------------------------------------------------- minimal ops

} // namespace at::native::lggpu
