// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: ops_ew.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include "lggpu_backend.h"

namespace at::native::lggpu {

at::Tensor empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_lggpu(), "expected a lggpu device, got ", device);
  TORCH_CHECK(
      c10::layout_or_default(layout_opt) == c10::Layout::Strided,
      "lggpu: non-strided layouts are not supported");
  TORCH_CHECK(
      !c10::pinned_memory_or_default(pin_memory_opt),
      "lggpu: pinned memory is CPU-only");
  ensure_registered();
  constexpr c10::DispatchKeySet lggpu_dks(c10::DispatchKey::LGGPU);
  return at::detail::empty_generic(
      size, at::GetAllocator(at::kLGGPU), lggpu_dks, dtype, memory_format_opt);
}

at::Tensor empty_strided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_lggpu(), "expected a lggpu device, got ", device);
  TORCH_CHECK(
      c10::layout_or_default(layout_opt) == c10::Layout::Strided,
      "lggpu: non-strided layouts are not supported");
  TORCH_CHECK(
      !c10::pinned_memory_or_default(pin_memory_opt),
      "lggpu: pinned memory is CPU-only");
  ensure_registered();
  constexpr c10::DispatchKeySet lggpu_dks(c10::DispatchKey::LGGPU);
  return at::detail::empty_strided_generic(
      size, stride, at::GetAllocator(at::kLGGPU), lggpu_dks, dtype);
}

at::Tensor as_strided(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    std::optional<c10::SymInt> storage_offset) {
  return at::cpu::as_strided_symint(self, size, stride, storage_offset);
}

const at::Tensor& resize_(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    std::optional<at::MemoryFormat> memory_format) {
  return at::native::resize_(
      self, C10_AS_INTARRAYREF_SLOW(size), memory_format);
}

at::Tensor _reshape_alias(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride) {
  return at::native::_reshape_alias(
      self, C10_AS_INTARRAYREF_SLOW(size), C10_AS_INTARRAYREF_SLOW(stride));
}

// UMA means a device pointer is a host pointer: wrap it as a CPU tensor and let
// at::native::copy_ do the work (same trick as the OpenReg reference).
at::Tensor _copy_from(
    const at::Tensor& self,
    const at::Tensor& dst,
    bool non_blocking) {
  TORCH_CHECK(self.defined(), "lggpu: source tensor is not defined");
  TORCH_CHECK(dst.defined(), "lggpu: destination tensor is not defined");
  // UMA: the copy reads and writes host mappings, so an in-flight dispatch
  // would race it.
  LggpuSyncBeforeHostRead();
  if (self.device() == dst.device()) {
    // Fast parallel copy for contiguous-inner float32 views (e.g. attention
    // [B, S, H, D] <-> [B, H, S, D] transpose(1, 2).contiguous()), which would
    // otherwise fall into at::native::copy_'s slower single-thread path.
    if (self.scalar_type() == at::kFloat && dst.scalar_type() == at::kFloat &&
        dst.is_contiguous() && dst.sizes().equals(self.sizes()) &&
        self.dim() == 4 && self.stride(-1) == 1 && dst.numel() >= 16384) {
      const int64_t d0 = self.size(0), d1 = self.size(1), d2 = self.size(2),
                    d3 = self.size(3);
      const int64_t st0 = self.stride(0), st1 = self.stride(1),
                    st2 = self.stride(2);
      const float* sp = self.data_ptr<float>();
      float* dp = dst.data_ptr<float>();
      const size_t row_bytes = static_cast<size_t>(d3) * sizeof(float);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (int64_t i0 = 0; i0 < d0; ++i0) {
        for (int64_t i1 = 0; i1 < d1; ++i1) {
          const float* s_slice = sp + i0 * st0 + i1 * st1;
          float* d_slice = dp + (i0 * d1 + i1) * d2 * d3;
          for (int64_t i2 = 0; i2 < d2; ++i2) {
            std::memcpy(d_slice + i2 * d3, s_slice + i2 * st2, row_bytes);
          }
        }
      }
      return dst;
    }
    at::Tensor dst_cpu = at::from_blob(
        dst.data_ptr(),
        dst.sizes(),
        dst.strides(),
        dst.options().device(at::kCPU));
    const at::Tensor self_cpu = at::from_blob(
        self.data_ptr(),
        self.sizes(),
        self.strides(),
        self.options().device(at::kCPU));
    at::native::copy_(dst_cpu, self_cpu, non_blocking);
  } else if (self.is_cpu()) {
    at::Tensor dst_cpu = at::from_blob(
        dst.data_ptr(),
        dst.sizes(),
        dst.strides(),
        dst.options().device(at::kCPU));
    at::native::copy_(dst_cpu, self, non_blocking);
  } else {
    const at::Tensor self_cpu = at::from_blob(
        self.data_ptr(),
        self.sizes(),
        self.strides(),
        self.options().device(at::kCPU));
    at::native::copy_(const_cast<at::Tensor&>(dst), self_cpu, non_blocking);
  }
  return dst;
}

at::Tensor _copy_from_and_resize(
    const at::Tensor& self,
    const at::Tensor& dst) {
  at::native::resize_(dst, self.sizes(), std::nullopt);
  return at::native::copy_(const_cast<at::Tensor&>(dst), self, false);
}

// A CPU tensor that ALIASES a contiguous lggpu tensor's host mapping, no copy.
//
// UMA: a BO's CPU mapping IS the device memory, and .to(kCPU) still memcpys it
// at 4.3 GB/s (measured: 32 MiB in 7.46 ms, STATUS G7 round 1) -- 27% of a
// large fallback call.  This is for INTERNAL fallbacks only: the public
// to(kCPU) keeps torch's "independent copy" contract, because a caller that
// mutates the result would otherwise write through into device memory.  The
// deleter holds the source tensor alive, so the alias cannot outlive the BO it
// points into.
at::Tensor cpu_alias(const at::Tensor& t) {
  // The alias is a host read of device memory, so an in-flight dispatch must be
  // waited out or the CPU kernel sees half-written values.
  LggpuSyncBeforeHostRead();
  // LGGPU_TORCH_NO_ALIAS=1 forces the copying form, which is what the A/B
  // needs: an alias makes the CPU kernel read straight out of the BO's GTT
  // mapping, and that mapping is NOT cached like a malloc'd buffer.  At 1 MiB
  // the alias wins (0.385 vs 0.463 ms) because the copy is the whole overhead;
  // at 33 MiB the uncached reads lose to "copy once, then read from cache".
  if (Cfg().no_alias)
    return t.to(at::kCPU);
  if (!t.defined() || !t.is_lggpu() || !t.is_contiguous())
    return t.to(at::kCPU);
  const BoCtx* c = BoOf(t);
  if (c == nullptr || c->cpu == nullptr)
    return t.to(at::kCPU);
  auto* base =
      static_cast<uint8_t*>(c->cpu) + t.storage_offset() * t.element_size();
  return at::from_blob(
      base,
      t.sizes(),
      [keep = t](void*) mutable { keep.reset(); },
      t.options().device(at::kCPU));
}

at::Scalar _local_scalar_dense(const at::Tensor& self) {
  LggpuSyncBeforeHostRead();
  return at::cpu::_local_scalar_dense(self);
}

bool _has_compatible_shallow_copy_type(const at::Tensor&, const at::Tensor&) {
  return true;
}

at::Tensor& set_source_Tensor_(at::Tensor& self, const at::Tensor& source) {
  return at::native::set_tensor_(self, source);
}

at::Tensor& set_source_Storage_(at::Tensor& self, at::Storage source) {
  return at::cpu::set_(self, source);
}

at::Tensor& set_source_Storage_storage_offset_(
    at::Tensor& self,
    at::Storage storage,
    int64_t storage_offset,
    c10::IntArrayRef size,
    c10::IntArrayRef stride) {
  return at::cpu::set_(self, storage, storage_offset, size, stride);
}

at::Tensor view(const at::Tensor& self, c10::SymIntArrayRef size) {
  return at::native::view(self, C10_AS_INTARRAYREF_SLOW(size));
}

// ---------------------------------------------------------------- device add
// First op that runs on the device itself: ew_add_f32.lgb reads the three KCD
// BOs directly (no staging copies), because a torch tensor's storage *is* the
// BO.
//
// The image is a native v5 image (lggpu_native.h): 14-dword header, one 4-dword
// record per argument (kind, size, offset), then the instructions.  ABI 5 keeps
// a 100-byte geometry record at the END of the argument block; leaving it
// zeroed is what faulted the provider's first attempt, so it is filled exactly
// as lggpu_kcd_internal.h EwLaunchLocked does.

// One small image PER OPERATOR, cached by path.
//
// A single multi-op image is not an option on this carrier:
// kernels/ew_f32_tk.cl (14840 B, four operators behind an `op` scalar)
// measured 4.1x slower at 18 waves and 18.3x at 128 than the 2856 B
// single-operator mul image, and returned wrong values once the wave count
// passed ~40 (n=65536: 4096 of 65536 elements wrong).  The small images are
// exact and fast at every size measured (n = 8960 / 65536 / 262144: 0.0532 /
// 0.1076 / 0.3435 ms, all bit-equal to the CPU), so the family is one image per
// op and the host keeps them all resident -- switching images by reloading
// costs ~0.5 ms per switch (G7-perf.md 14.2), and a decode layer alternates add
// and mul.
std::vector<EwImageSlot> g_ew_images;

// Loads `path` into `img` if it is not loaded yet.
bool LoadEwImage(EwImage& img, const char* path) {
  if (img.loaded)
    return true;
  // The legacy v5 images stay reachable through LGGPU_EW_ADD_IMAGE and this
  // loader branches on argument count, so add_f32_abi5.lgb, add_f32_flags.lgb
  // and the 5-argument add_f32_tk.lgb still work.
  std::vector<uint8_t> bytes;
  std::string source;
  if (!lggpu_read_kernel_image(path, &bytes, &source)) {
    fprintf(stderr, "lggpu: cannot open elementwise image %s\n", path);
    return false;
  }
  if (bytes.empty() || bytes.size() > (512u << 10)) {
    fprintf(
        stderr,
        "lggpu: elementwise image %s has unusable size %zu\n",
        path,
        bytes.size());
    return false;
  }

  const uint32_t* w = reinterpret_cast<const uint32_t*>(bytes.data());
  const uint32_t words = static_cast<uint32_t>(bytes.size() / 4);
  // The version word is the image's ABI, not a range of features: every version
  // from 3 up is shaped the same way here, and this loader only has to know
  // that the header it is holding came from our compiler.  ABI 6 images (the
  // ones that read their argument record from s6:s7) were being refused here
  // even though nothing below this line depends on 5; the elementwise set has
  // not been rebuilt for ABI 6 yet, which is exactly why the gate must not be
  // the thing that decides it.
  if (words < 14 || w[0] != 0x4c47434cu || w[1] < 3 || w[1] > 6 ||
      w[2] != bytes.size()) {
    fprintf(stderr, "lggpu: elementwise image %s has a bad header\n", path);
    return false;
  }
  // Refuse ABI-4 images by default.  kernels/add_f32.lgb (592 B, the first
  // image this project built) returns WRONG VALUES -- measured maxabs 5.4 at n
  // = 8192, identical under both the one-wave and the pre-G7 squared geometry,
  // so it is the image and not the geometry -- and nothing else in the tree
  // uses ABI 4. Failing loudly here beats a quiet wrong result if someone
  // points LGGPU_EW_ADD_IMAGE at it.  LGGPU_EW_ALLOW_V4=1 still allows the old
  // path for anyone porting it.
  if (w[1] < 5 && !Cfg().ew_allow_v4) {
    fprintf(
        stderr,
        "lggpu: ew_add image %s is ABI %u; refusing (add_f32.lgb is known to "
        "return wrong values, see G7-perf.md; LGGPU_EW_ALLOW_V4=1 to force)\n",
        path,
        w[1]);
    return false;
  }
  // Instructions only.  The driver copies from lggpu_native_code_word(image),
  // and starting the CP on the header instead has cost the provider a wedged
  // device (lggpu_kcd_image.cc: a 72-byte header latched it on 2026-11-07). The
  // code area begins with the patch bridge, so pgm entry = BO base is still
  // correct.
  const uint32_t code_start_word = 14 + 4 * w[4] + 2 * w[5];
  const uint32_t insn_bytes = w[11];
  const size_t code_end = static_cast<size_t>(code_start_word) * 4 + insn_bytes;
  if (code_end > bytes.size()) {
    fprintf(stderr, "lggpu: elementwise image %s is truncated\n", path);
    return false;
  }
  // Whole image in the BO (the layout the first retiring run used), but
  // prog_va points at the instruction area, so the CP starts on the bridge and
  // the header bytes are only data.  Both halves of the earlier evidence are
  // satisfied: the run that retired copied the whole image, the run that hung
  // started the CP in the middle of that copy.
  // LGGPU_TORCH_CODE_VA places the code BO at a chosen VA (the provider's
  // dispatches sit at 0x710000000 and complete in 0.68 ms; ours sat at
  // 0x90000xxxx and took ~112 ms, so this tests whether the instruction fetch
  // cares where the code lives).
  if (Cfg().code_va != 0)
    g_pool.next_va = Cfg().code_va;
  BoCtx* ctx = g_pool.alloc(bytes.size());
  if (ctx == nullptr) {
    fprintf(
        stderr,
        "lggpu: no BO for the elementwise image %s (%zu bytes, next_va=0x%llx)\n",
        path,
        bytes.size(),
        (unsigned long long)g_pool.next_va);
    return false;
  }
  std::memcpy(ctx->cpu, bytes.data(), bytes.size());

  img.loaded = true;
  img.version = w[1];
  img.arg_count = w[4];
  img.patch_count = w[5];
  img.kernarg_bytes = w[6];
  img.vgpr = w[7];
  img.sgpr = w[8];
  img.insn_bytes = w[11];
  img.code_start_word = code_start_word;
  img.code_va = ctx->va;
  img.code_bo = ctx;
  img.header.assign(w, w + code_start_word);
  fprintf(
      stderr,
      "lggpu: ew image loaded: %s va=0x%llx kernarg=%u sgpr=%u vgpr=%u args=%u insn=%u\n",
      path,
      (unsigned long long)img.code_va,
      img.kernarg_bytes,
      img.sgpr,
      img.vgpr,
      img.arg_count,
      img.insn_bytes);
  return true;
}

// Returns the resident image for `path`, loading it the first time it is seen.
const EwImage* EwImageFor(const char* path) {
  for (EwImageSlot& e : g_ew_images)
    if (e.path == path)
      return &e.img;
  EwImageSlot e;
  e.path = path;
  if (!LoadEwImage(e.img, path))
    return nullptr;
  g_ew_images.push_back(std::move(e));
  return &g_ew_images.back().img;
}

// Fills the argument block, then dispatches one work-group per 32 items.
// ABI 5 keeps a 100-byte geometry record at the end of the argument block; ABI
// 4 has no such record (its geometry travels in the KCD parameter copy the
// launcher makes), so only fill it when the image says it is there.
bool LaunchEw(
    const EwImage& img,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t out_va,
    uint32_t items) {
  if (!img.loaded)
    return false;
  if (img.version >= 5 && img.kernarg_bytes < 100)
    return false;
  // +16 bytes of headroom: the launcher writes its own hidden geometry at
  // kernarg_size-16.  With exactly the image's own size that lands inside the
  // ABI-4 geometry record (at 92..107 for a 108-byte block, i.e. on top of
  // NumWorkgroups[0]), and the kernel then loops over one group -- measured:
  // 1024 fp32 items, one work-group written.  Sixteen spare bytes move the
  // launcher's copy past the record instead.
  std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
  // Argument count decides the kernel family (kernels/add_f32*.cl):
  //   3 args  -- (a, b, out):            the original guard-free kernel
  //   4 ptrs  -- (a, b, out, flags):     kernel-side per-item completion bitmap
  //   4 ptrs + 1 scalar -- (a,b,out,cnt,n): add_f32_tk.cl, ticket claims
  //   4 ptrs + 2 scalars -- (a,b,out,cnt,n,op): ew_f32_tk.cl, ticket + op
  const bool ticket = img.arg_count >= 5;
  // Must match CHUNK in kernels/add_f32_tk.cl.  Launching fewer waves than the
  // kernel's claims need would silently skip a tail; more is safe (surplus
  // claims clamp onto the last element and write it again).
  constexpr uint32_t kTicketChunk = 16;
  BoCtx* cnt_bo = nullptr;
  BoCtx* flags_bo = nullptr;
  bool flags_mode = false;
  if (ticket) {
    cnt_bo = g_pool.alloc(64u << 10);
    if (cnt_bo == nullptr)
      return false;
    // Only bytes [1280, 2272) are used (cnt[320 + lane*8]), so 4 KiB is ample;
    // an uncached GTT write is ~10 GB/s here, i.e. well under a microsecond.
    std::memset(cnt_bo->cpu, 0, 4u << 10);
  }
  const uint64_t slots[4] = {
      a_va, b_va, out_va, cnt_bo != nullptr ? cnt_bo->va : 0ull};
  uint32_t slot_i = 0;
  for (uint32_t i = 0; i < img.arg_count; ++i) {
    // Re-read the record from the image copy kept in the BO (offset 56 + 16*i).
    const uint32_t* image = img.header.data();
    const uint32_t kind = image[14 + 4 * i + 0];
    const uint32_t size = image[14 + 4 * i + 1];
    const uint32_t offset = image[14 + 4 * i + 2];
    if (kind == 1) {
      if (slot_i >= (ticket ? 4u : 3u) || size != 8 ||
          offset + 8 > kernarg.size())
        return false;
      uint64_t va = slots[slot_i++];
      if (!ticket && slot_i == 4u) {
        // Fourth POINTER on a non-ticket image is the completion bitmap: one
        // byte per work-item, zeroed per dispatch.
        flags_mode = true;
        flags_bo = g_pool.alloc(static_cast<size_t>(items));
        if (flags_bo == nullptr)
          return false;
        std::memset(flags_bo->cpu, 0, static_cast<size_t>(items));
        va = flags_bo->va;
      }
      std::memcpy(kernarg.data() + offset, &va, 8);
    } else {
      // The one scalar is the element count (the ticket kernel needs it to
      // clamp; the guard-free kernels ignore it).  The four-operator image that
      // would have needed a second scalar is not used (see EwImageSlot).
      if (size != 4 || offset + 4 > kernarg.size())
        return false;
      std::memcpy(kernarg.data() + offset, &items, 4);
    }
  }
  // ABI 5 geometry record: the kernel reads it through fixed-address loads.
  const uint32_t groups = items / kEwWorkgroup;
  // One wave per ticket claim: ceil(items / (32*CHUNK)) waves, floored at 12 so
  // a small op still fills the machine (surplus claims clamp, see the kernel).
  // The record says groups = 1 for the ticket family for the same reason the
  // gemv family does: the work is distributed by the claim, not by the compiled
  // group loop, and anything else makes every wave walk every group.
  int64_t waves = ticket
      ? (static_cast<int64_t>(items) + 32 * kTicketChunk - 1) /
          (32 * kTicketChunk)
      : 0;
  if (ticket && waves < 12)
    waves = 12;
  // MAXCLAIM in kernels/add_f32_tk.cl is a literal 4096; past it the claims
  // wrap and elements would be computed twice while others are skipped, so
  // refuse and let the caller take the host path (sizeof one dispatch = 2 M
  // elements).
  if (ticket && waves > 4096)
    return false;
  if (img.version >= 5) {
    const uint32_t rec = img.kernarg_bytes - 100;
    WriteGemm32Record(
        kernarg.data(),
        rec,
        static_cast<uint64_t>(items),
        ticket ? 1u : groups,
        kEwWorkgroup);
  } else {
    // ABI 4 carries the same 100-byte record (lggpu_native.h geometry =
    // align8(public args); rusticl kernel.rs:1299 gives the field layout) but
    // keeps only its first 84 bytes and has the *driver* patch seven `s_mov`
    // immediates in the code from it.  Without the patches every one of those
    // constants stays zero, the kernel's group loop runs once, and the launch
    // retires having written one work-group -- measured here: sum 96 instead of
    // 3072 for 1024 fp32 items.
    //
    //   +24 WorkGroupOffsets[0]  (u64) = 0
    //   +48 GlobalWorkSize[0]    (u64) = items
    //   +72 NumWorkgroups[0]     (u32) = groups
    const uint32_t* image = img.header.data();
    uint32_t args_end = 0;
    for (uint32_t i = 0; i < img.arg_count; ++i) {
      const uint32_t off = image[14 + 4 * i + 2];
      const uint32_t size = image[14 + 4 * i + 1];
      if (off + size > args_end)
        args_end = off + size;
    }
    const uint32_t geometry = (args_end + 7u) & ~7u;
    if (geometry + 84u > kernarg.size())
      return false;
    auto put_u32g = [&](uint32_t off, uint32_t v) {
      std::memcpy(kernarg.data() + geometry + off, &v, 4);
    };
    auto put_u64g = [&](uint32_t off, uint64_t v) {
      std::memcpy(kernarg.data() + geometry + off, &v, 8);
    };
    put_u64g(24, 0);
    put_u64g(48, static_cast<uint64_t>(items));
    put_u32g(72, groups);
    // Apply the seven patch records: value = the 32-bit word at the blob offset
    // the record names, or the launch's local size for the UINT32_MAX source.
    const uint32_t patch_base = 14 + 4 * img.arg_count;
    const uint32_t patch_count = img.patch_count;
    uint32_t* code_words = static_cast<uint32_t*>(img.code_bo->cpu);
    for (uint32_t slot = 0; slot < patch_count && slot < 7; ++slot) {
      const uint32_t blob_off = image[patch_base + 2 * slot];
      const uint32_t code_idx = image[patch_base + 2 * slot + 1];
      uint32_t value = kEwWorkgroup;
      if (blob_off != 0xffffffffu) {
        if (blob_off + 4 > kernarg.size())
          return false;
        std::memcpy(&value, kernarg.data() + blob_off, 4);
      }
      // p[1] indexes the code area, and the code BO now *is* that area (the
      // header is no longer copied in), so the dword to change is code_idx.
      if (code_idx + 1 >= img.insn_bytes / 4)
        return false;
      code_words[code_idx] = value;
    }
  }

  LaunchSpec spec;
  spec.drm_fd = g_pool.drm_fd;
  // Entry = instruction area (the patch bridge is its first bytes), not the
  // header: the image carries the header only as data now.
  spec.prog_va =
      img.code_va + static_cast<uint64_t>(img.code_start_word) * 4ull;
  spec.sgpr = img.sgpr;
  spec.vgpr = img.vgpr;
  spec.lds = kEwLds;
  // kernels/add_f32.cl declares no local memory, so the launcher's 128 KiB
  // scratch memset (a CPU write into private VRAM at ~0.7 GB/s, ~190 us per
  // dispatch) is pure waste for it -- see the flag's comment in
  // kcd/lggpu_kcd_launch.h and G6 round 7.
  spec.skip_sm_zero = 1;
  // The provider's device dispatches declare lds=16384 (its SPEC dump) while
  // ours used 512 and paid ~100 ms per dispatch; this knob tests whether the
  // shared-memory declaration is what sets that floor.
  if (Cfg().lds > 0)
    spec.lds = static_cast<uint32_t>(Cfg().lds);
  spec.kernarg = kernarg.data();
  spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
  // The record already says `groups = items / wg`, and the COMPILED group loop
  // makes every launched wave walk all of those groups -- so launching
  // items/wg waves did (items/wg)^2 group executions instead of items/wg.  For
  // n = 65536 that is 4.19M instead of 2048, and the kernel really did spend
  // 89.6 ms of GPU time on it (perf + the launcher's own elapsed_us=89606;
  // work/gate0/G7-perf.md).  ONE wave is the shape the record describes, and it
  // is exact: measured maxabs 0 at n = 1024 / 8192 / 65536, and 65536 went
  // 77.4 -> 1.04 ms (74x), 8192 1.12 -> 0.168 (6.7x), 1024 unchanged (floor).
  // LGGPU_EW_ALL_WAVES=1 restores the old squared shape for the A/B.
  const bool one_wave = !Cfg().ew_all_waves;
  // Ticket family: one wave per claim, and the claims cover the elements; the
  // record's groups is 1.  Legacy families keep the one-wave shape (their work
  // index comes from the compiled group loop, which needs exactly one wave).
  spec.grid[0] = ticket ? static_cast<uint32_t>(waves * 32)
                        : (one_wave ? kEwWorkgroup : items);
  spec.grid[1] = 1;
  spec.grid[2] = 1;
  spec.wg[0] = kEwWorkgroup;
  spec.wg[1] = 1;
  spec.wg[2] = 1;
  if (Cfg().selftest_ew) {
    // Print the whole launch before it goes out: a dispatch that never
    // completes leaves nothing behind but a wedged VM, and each attempt costs a
    // power cycle, so one printed launch is worth more than one blind attempt.
    fprintf(
        stderr,
        "lggpu: SELFTEST prog_va=0x%llx sgpr=%u vgpr=%u lds=%u grid=%u,%u,%u wg=%u,%u,%u "
        "kernarg=%u a=0x%llx b=0x%llx o=0x%llx items=%u groups=%u\n",
        (unsigned long long)spec.prog_va,
        spec.sgpr,
        spec.vgpr,
        spec.lds,
        spec.grid[0],
        spec.grid[1],
        spec.grid[2],
        spec.wg[0],
        spec.wg[1],
        spec.wg[2],
        spec.kernarg_size,
        (unsigned long long)a_va,
        (unsigned long long)b_va,
        (unsigned long long)out_va,
        items,
        groups);
    const uint32_t* k = reinterpret_cast<const uint32_t*>(kernarg.data());
    fprintf(stderr, "lggpu: SELFTEST kernarg words:");
    for (uint32_t i = 0; i < spec.kernarg_size / 4 && i < 34; ++i)
      fprintf(stderr, " %08x", k[i]);
    fprintf(stderr, "\n");
    return false;
  }
  const bool prof = Cfg().prof;
  const bool prof_poll = prof;
  const auto t0 = std::chrono::steady_clock::now();
  // With a kernel-side bitmap the driver wait is redundant and would cost
  // ~100 ms on its own, so submit without waiting and let the bitmap say when
  // the work is done.  The ticket family always waits: its claim page must stay
  // owned until the dispatch retires.
  const bool async_this = flags_mode || (async_submit_mode() && !ticket);
  int rc =
      async_this ? lggpu_kcd_launch_submit(&spec) : lggpu_kcd_launch_run(&spec);
  if (cnt_bo != nullptr) {
    g_pool.free_ctx(cnt_bo);
    cnt_bo = nullptr;
  }
  if (prof) {
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    fprintf(
        stderr,
        "lggpu: PROF add launch=%.1f us async=%d items=%u\n",
        us,
        async_submit_mode() ? 1 : 0,
        items);
  }
  if (rc != 0)
    fprintf(stderr, "lggpu: ew_add launch rc=%d (items=%u)\n", rc, items);
  if (rc == 0 && flags_mode) {
    if (Cfg().defer) {
      // Batching probe: submit and keep the bitmap, collect it in
      // _C.device_flush().
      g_pending.push_back({flags_bo, items});
      return true;
    }
    // Poll the kernel's own completion bitmap.  This is the strict signal: a
    // byte is set only after that work-item executed its output store, so all
    // `items` bytes set means every element was written -- unlike the driver's
    // completion word (~100 ms late) or the CP fetch timestamp (too early:
    // measured one wrong result in four on a slow kernel).
    volatile uint8_t* f = static_cast<volatile uint8_t*>(flags_bo->cpu);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    size_t done = 0;
    while (done < static_cast<size_t>(items)) {
      done = 0;
      for (uint32_t i = 0; i < items; ++i)
        done += (f[i] != 0) ? 1u : 0u;
      if (done >= static_cast<size_t>(items))
        break;
      if (std::chrono::steady_clock::now() > deadline) {
        fprintf(
            stderr,
            "lggpu: ew_add completion bitmap timed out (%zu/%u)\n",
            done,
            static_cast<unsigned>(items));
        rc = -ETIMEDOUT;
        break;
      }
    }
    if (prof_poll) {
      fprintf(
          stderr,
          "lggpu: PROF add bitmap_done=%zu/%u\n",
          done,
          static_cast<unsigned>(items));
    }
    g_pool.free_ctx(flags_bo);
    flags_bo = nullptr;
  } else if (flags_bo != nullptr) {
    g_pool.free_ctx(flags_bo);
  }
  return rc == 0;
}

// Collect every bitmap kept by LGGPU_TORCH_DEFER=1.  Returns the number that
// never completed (0 means all did).
int device_flush() {
  int pending = 0;
  for (auto& entry : g_pending) {
    volatile uint8_t* f = static_cast<volatile uint8_t*>(entry.first->cpu);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    size_t done = 0;
    while (done < static_cast<size_t>(entry.second)) {
      done = 0;
      for (int64_t i = 0; i < entry.second; ++i)
        done += (f[i] != 0) ? 1u : 0u;
      if (done >= static_cast<size_t>(entry.second))
        break;
      if (std::chrono::steady_clock::now() > deadline) {
        ++pending;
        break;
      }
    }
    g_pool.free_ctx(entry.first);
  }
  g_pending.clear();
  return pending;
}

// Shared body for the fp32 elementwise family: add / mul / sub / relu.  All
// four run through kernels/ew_f32_tk.cl, selected by the `op` scalar, because a
// second image would need a second EwImage slot in a loader+launcher pair that
// is written against a single global (see the kernel header for why there is no
// sigmoid: the backend cannot select an fdiv, so 1/(1+exp(-x)) does not compile
// at all).
//
// The contract is the same for every op: same dtype, both contiguous, EQUAL
// numel (the kernel walks flat indices, so broadcasting is not expressible) and
// a numel that is a multiple of the work-group size, because the kernel
// processes whole groups and would otherwise read/write past the buffers.
at::Tensor ew_binary(int op, const at::Tensor& self, const at::Tensor& other) {
  // EQUAL SHAPES, not equal numel.  numel equality is not enough because
  // PyTorch BROADCASTS: `w [1536] * x [1,1536]` has equal numels and different
  // shapes, the kernel's flat walk produces the right 1536 values, and then
  // `empty_like(self)` hands back a 1-D tensor where the caller expects
  // (1,1536).  Found by the end-to-end model probe (run_hf_like.py, G7-perf.md
  // 33) inside the RMSNorm's `weight * hidden` -- which is exactly the pattern
  // the 1-D unit tests cannot see. Identical to the `add`-returns-1-D bug of
  // round 4, one broadcast away.
  bool device_ok = self.is_lggpu() && other.is_lggpu() &&
      self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
      self.is_contiguous() && other.is_contiguous() &&
      self.sizes().equals(other.sizes());
  if (device_ok) {
    const int64_t numel = self.numel();
    if (numel == 0 || (numel % kEwWorkgroup) != 0)
      device_ok = false;
  }
  // Fast UMA host path for ALL fp32 elementwise ops (op in {0, 1, 3}):
  // OpenMP + 128-bit LSX runs at full 8-core host bandwidth (~10+ GB/s),
  // 4-6x faster than add_f32_tk.lgb across both small decode tensors and
  // 512x512 diffusion feature maps, unless LGGPU_EW_ADD_IMAGE overrides.
  if (self.is_lggpu() && other.is_lggpu() && self.scalar_type() == at::kFloat &&
      other.scalar_type() == at::kFloat && self.is_contiguous() &&
      other.is_contiguous() && self.sizes().equals(other.sizes()) &&
      self.numel() > 0 && (op == 0 || op == 1 || op == 3) &&
      (Cfg().ew_add_image == nullptr || Cfg().ew_add_image[0] == '\0')) {
    const BoCtx* a = BoOf(self);
    const BoCtx* b = BoOf(other);
    if (a != nullptr && b != nullptr && !a->vram_suballoc &&
        !b->vram_suballoc) {
      at::Tensor out = at::empty_like(self);
      const BoCtx* o = BoOf(out);
      if (o != nullptr && !o->vram_suballoc) {
        LggpuSyncBeforeHostRead();
        at::native::lsx_ew_f32(
            op,
            self.data_ptr<float>(),
            other.data_ptr<float>(),
            out.data_ptr<float>(),
            self.numel());
        return out;
      }
    }
  }
  // One small image per operator, all resident (EwImageSlot explains why not
  // one image with a selector).
  static const char* const kEwNames[4] = {
      "add_f32_tk.lgb", "mul_f32_tk.lgb", "relu_f32_tk.lgb", "sub_f32_tk.lgb"};
  std::string path_str = lggpu_kernel_path(kEwNames[op & 3]);
  const char* path = path_str.c_str();
  if (Cfg().ew_add_image != nullptr && Cfg().ew_add_image[0] != '\0')
    path = Cfg().ew_add_image;
  const EwImage* img =
      (device_ok && BoOf(self) != nullptr && BoOf(other) != nullptr)
      ? EwImageFor(path)
      : nullptr;
  if (img != nullptr) {
    const int64_t numel = self.numel();
    const bool prof2 = Cfg().prof;
    const auto p0 = std::chrono::steady_clock::now();
    // empty_like, not empty({numel}): the kernel walks flat indices, so the
    // result's SHAPE has to come from the input.  This was `{numel}` -- a 1-D
    // tensor -- which is invisible to every 1-D test the backend had
    // (accept_add, bench_ops) and silently turns `h + a` into a flat vector
    // inside a real model.  Found by the end-to-end decode probe on 2026-11-26,
    // not by a unit test; `decode_step_bench.py` now covers it.
    at::Tensor out = at::empty_like(self);
    const auto p1 = std::chrono::steady_clock::now();
    const BoCtx* a = BoOf(self);
    const BoCtx* b = BoOf(other);
    const BoCtx* o = BoOf(out);
    if (a != nullptr && b != nullptr && o != nullptr) {
      const uint64_t a_va =
          a->va + static_cast<uint64_t>(self.storage_offset()) * 4u;
      const uint64_t b_va =
          b->va + static_cast<uint64_t>(other.storage_offset()) * 4u;
      const uint64_t o_va =
          o->va + static_cast<uint64_t>(out.storage_offset()) * 4u;
      const bool launched =
          LaunchEw(*img, a_va, b_va, o_va, static_cast<uint32_t>(numel));
      if (prof2) {
        const auto p2 = std::chrono::steady_clock::now();
        fprintf(
            stderr,
            "lggpu: PROF ew_binary op=%d alloc=%.1f us launch=%.1f us ok=%d\n",
            op,
            std::chrono::duration<double, std::micro>(p1 - p0).count(),
            std::chrono::duration<double, std::micro>(p2 - p1).count(),
            launched ? 1 : 0);
      }
      if (launched)
        return out;
    }
  }
  // Host path: correct for every shape/dtype; the device path above is the
  // optimisation, not the definition.  op 2 is relu, whose second operand is
  // the same tensor -- copying it to the host as well was pure waste, and the
  // old fallback evaluated relu as add(x, x) = 2*x.
  at::Tensor self_cpu = self.to(at::kCPU);
  at::Tensor out = op == 2 ? at::relu(self_cpu)
      : op == 1            ? at::mul(self_cpu, other.to(at::kCPU))
      : op == 3            ? at::sub(self_cpu, other.to(at::kCPU))
                           : at::add(self_cpu, other.to(at::kCPU));
  const auto dst_dev = self.is_lggpu() ? self.device() : other.device();
  return out.to(dst_dev);
}

bool TryUmaBroadcastOrStrided(
    int op,
    const at::Tensor& self,
    const at::Tensor& other,
    at::Tensor* out_tensor) {
  if (!self.is_lggpu() || !other.is_lggpu() ||
      self.scalar_type() != at::kFloat || other.scalar_type() != at::kFloat ||
      self.numel() == 0 || other.numel() == 0) {
    return false;
  }
  const BoCtx* a = BoOf(self);
  const BoCtx* b = BoOf(other);
  if (a == nullptr || b == nullptr || a->vram_suballoc || b->vram_suballoc) {
    return false;
  }
  // 1) [..., N] op [N] (e.g. Linear bias)
  if (self.is_contiguous() && other.is_contiguous() && self.dim() >= 2 &&
      other.dim() == 1 && self.size(-1) == other.size(0)) {
    at::Tensor out = at::empty_like(self);
    const BoCtx* o = BoOf(out);
    if (o != nullptr && !o->vram_suballoc) {
      LggpuSyncBeforeHostRead();
      const int64_t mid = other.size(0);
      at::native::lsx_ew_broadcast_f32(
          op,
          self.data_ptr<float>(),
          other.data_ptr<float>(),
          out.data_ptr<float>(),
          self.numel() / mid,
          mid,
          1);
      *out_tensor = std::move(out);
      return true;
    }
  }
  // 2) Same-rank single contiguous block broadcast (e.g. [N,C,H,W] + [N,C,1,1]
  //    or [N,C,H,W] + [1,C,1,1] or [M,N] + [1,N])
  if (self.is_contiguous() && other.is_contiguous() &&
      self.dim() == other.dim() && self.numel() >= other.numel() &&
      !self.sizes().equals(other.sizes())) {
    const int64_t nd = self.dim();
    int64_t k0 = 0;
    while (k0 < nd && other.size(k0) == 1 && self.size(k0) >= 1) {
      // keep advancing only if later dims match cleanly or size differs
      if (self.size(k0) == 1 && k0 + 1 < nd &&
          other.size(k0 + 1) == self.size(k0 + 1))
        break;
      ++k0;
    }
    int64_t k1 = k0;
    while (k1 < nd && other.size(k1) == self.size(k1))
      ++k1;
    bool ok = (k1 > k0);
    for (int64_t d = k1; d < nd && ok; ++d) {
      if (other.size(d) != 1)
        ok = false;
    }
    if (ok) {
      int64_t outer = 1, mid = 1, inner = 1;
      for (int64_t d = 0; d < k0; ++d)
        outer *= self.size(d);
      for (int64_t d = k0; d < k1; ++d)
        mid *= self.size(d);
      for (int64_t d = k1; d < nd; ++d)
        inner *= self.size(d);
      if (mid == other.numel() && outer * mid * inner == self.numel()) {
        at::Tensor out = at::empty_like(self);
        const BoCtx* o = BoOf(out);
        if (o != nullptr && !o->vram_suballoc) {
          LggpuSyncBeforeHostRead();
          at::native::lsx_ew_broadcast_f32(
              op,
              self.data_ptr<float>(),
              other.data_ptr<float>(),
              out.data_ptr<float>(),
              outer,
              mid,
              inner);
          *out_tensor = std::move(out);
          return true;
        }
      }
    }
  }
  // 3) 2D-strided same-shape tensors with contiguous last dim (e.g. chunk(2,
  // -1) in GEGLU)
  auto is_row_strided = [](const at::Tensor& t) -> bool {
    if (t.dim() < 2 || t.stride(-1) != 1 || t.stride(-2) < t.size(-1))
      return false;
    for (int64_t d = 0; d < t.dim() - 2; ++d) {
      if (t.stride(d) != t.size(d + 1) * t.stride(d + 1))
        return false;
    }
    return true;
  };
  if (self.sizes().equals(other.sizes()) &&
      (!self.is_contiguous() || !other.is_contiguous()) &&
      is_row_strided(self) && is_row_strided(other)) {
    at::Tensor out = at::empty(self.sizes(), self.options());
    const BoCtx* o = BoOf(out);
    if (o != nullptr && !o->vram_suballoc) {
      LggpuSyncBeforeHostRead();
      const int64_t cols = self.size(-1);
      const int64_t rows = self.numel() / cols;
      at::native::lsx_ew_strided2d_f32(
          op,
          self.data_ptr<float>(),
          other.data_ptr<float>(),
          out.data_ptr<float>(),
          rows,
          cols,
          self.stride(-2),
          other.stride(-2));
      *out_tensor = std::move(out);
      return true;
    }
  }
  return false;
}

at::Tensor add_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha) {
  if (alpha.toDouble() == 1.0) {
    at::Tensor fast_out;
    if (TryUmaBroadcastOrStrided(0, self, other, &fast_out))
      return fast_out;
  }
  // alpha != 1 is not expressible by the kernel, and adding it here would put a
  // multiply in front of a memory-bound op; the host path is exact.
  if (alpha.toDouble() != 1.0) {
    const auto dst_dev = self.is_lggpu() ? self.device() : other.device();
    return at::add(self.to(at::kCPU), other.to(at::kCPU), alpha).to(dst_dev);
  }
  return ew_binary(0, self, other);
}

at::Tensor mul_tensor(const at::Tensor& self, const at::Tensor& other) {
  at::Tensor fast_out;
  if (TryUmaBroadcastOrStrided(1, self, other, &fast_out))
    return fast_out;
  return ew_binary(1, self, other);
}

at::Tensor sub_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha) {
  if (alpha.toDouble() == 1.0) {
    at::Tensor fast_out;
    if (TryUmaBroadcastOrStrided(3, self, other, &fast_out))
      return fast_out;
  }
  if (alpha.toDouble() != 1.0) {
    const auto dst_dev = self.is_lggpu() ? self.device() : other.device();
    return at::sub(self.to(at::kCPU), other.to(at::kCPU), alpha).to(dst_dev);
  }
  return ew_binary(3, self, other);
}

// relu is unary; the kernel's second operand is simply the same buffer, which
// is unread for op 2.  In-place relu_ is deliberately not registered: the
// kernel writes a separate output buffer.
at::Tensor relu_tensor(const at::Tensor& self) {
  return ew_binary(2, self, self);
}

// aten::clone is deliberately NOT registered -- see the note at its entry in
// the registration block near the bottom of this file, and G7-perf.md 24.2.
// Short version: HF's repeat_kv materialises six copies of the KV cache through
// clone(Contiguous), which looks like an unregistered-op gap, but clone has a
// CompositeExplicitAutograd decomposition (empty_like + copy_) that already
// lands on our registered _copy_from at the same 3.4 GB/s host rate.
// Registering a LGGPU kernel for it changed nothing for repeat_kv and
// made the memory_format=None case 2.8x slower (3.367 -> 9.398 ms per 12.6 MB),
// so the experiment was reverted rather than kept.

// aten::cat: the KV-cache append of every decode step.
//
// Priced before writing it (leftover_bench.py, LG200 / cpu_fallback / no
// kernel), cat([past, new], dim=2) of a [1, 12, t, 128] fp32 cache:
//   t=128  0.79 MB  0.261 ms      t=512  3.15 MB  2.823 ms      t=2048 12.59
//   MB 10.439 ms
// i.e. 1.2 GB/s of useful data, against 5.5 GB/s for a registered
// device-to-device copy_ (copy_ aliases both BO mappings as CPU tensors, and on
// this UMA machine that IS the device memory).  The fallback is slow for a
// structural reason, not a memcpy one: it materialises the inputs as NEW host
// tensors, runs the cat there, then copies the result back -- three passes and
// two extra allocations of the whole cache.  The registered path is one pass of
// flat memcpys into the output BO.
//
// A device kernel would be faster still (9.5 GB/s vs 5.5), but a cat along an
// inner dim is a strided gather whose block count needs a runtime divide, which
// this compiler only accepts with a constant divisor (G7-perf.md 21.4).  The
// host loop below is per (outer index, input) and each block is contiguous, so
// it needs no division at all.
//
// Only the shape a cache append uses is handled: contiguous inputs, equal dtype
// and equal sizes except along `dim`.  Everything else takes the host path,
// which is where mismatched sizes raise the same error the CPU kernel raises.
at::Tensor cat_tensor(const at::ITensorListRef& tensors, int64_t dim) {
  // ITensorListRef, not TensorList: at::cat's declared signature is
  // `cat(const at::ITensorListRef&, int64_t)` and registering a TensorList
  // kernel for it fails the dispatcher's signature check at library load
  // ("Mismatch in kernel C++ signatures / operator: aten::cat").
  at::Tensor first;
  for (const at::Tensor& t : tensors) {
    first = t;
    break;
  }
  bool ok = first.defined();
  const int64_t ndim = ok ? first.dim() : 0;
  const auto dtype = ok ? first.scalar_type() : at::kFloat;
  if (ok && ndim == 0)
    ok = false;
  if (ok) {
    for (const at::Tensor& t : tensors) {
      if (!t.defined() || !t.is_lggpu() || t.scalar_type() != dtype ||
          t.dim() != ndim || !t.is_contiguous()) {
        ok = false;
        break;
      }
    }
  }
  if (ok) {
    if (dim < 0)
      dim += ndim;
    if (dim < 0 || dim >= ndim)
      ok = false;
  }
  std::vector<int64_t> sizes;
  int64_t total = 0;
  if (ok) {
    sizes.assign(first.sizes().begin(), first.sizes().end());
    for (const at::Tensor& t : tensors) {
      for (int64_t d = 0; d < ndim; ++d) {
        if (d != dim && t.size(d) != sizes[static_cast<size_t>(d)])
          ok = false;
      }
      total += t.size(dim);
    }
    if (ok)
      sizes[static_cast<size_t>(dim)] = total;
  }
  if (ok) {
    LggpuSyncBeforeHostRead();
    at::Tensor out = at::empty(sizes, first.options());
    const BoCtx* o = BoOf(out);
    if (o != nullptr) {
      const int64_t es = first.element_size();
      int64_t inner = 1, outer = 1;
      for (int64_t d = dim + 1; d < ndim; ++d)
        inner *= sizes[static_cast<size_t>(d)];
      for (int64_t d = 0; d < dim; ++d)
        outer *= sizes[static_cast<size_t>(d)];
      auto* dst = static_cast<uint8_t*>(o->cpu) + out.storage_offset() * es;
      const size_t out_block = static_cast<size_t>(total) * inner * es;
      bool mapped = true;
      for (const at::Tensor& t : tensors) {
        if (BoOf(t) == nullptr)
          mapped = false;
      }
      if (mapped && outer > 0 && inner > 0) {
        int64_t prefix = 0;
        for (const at::Tensor& t : tensors) {
          const BoCtx* s = BoOf(t);
          const auto* src =
              static_cast<const uint8_t*>(s->cpu) + t.storage_offset() * es;
          const size_t in_block = static_cast<size_t>(t.size(dim)) * inner * es;
          if (in_block > 0) {
            for (int64_t ob = 0; ob < outer; ++ob) {
              // Each (outer index, input) pair is one contiguous run on both
              // sides, which is what keeps this at memcpy speed.
              std::memcpy(
                  dst + static_cast<size_t>(ob) * out_block +
                      static_cast<size_t>(prefix) * inner * es,
                  src + static_cast<size_t>(ob) * in_block,
                  in_block);
            }
          }
          prefix += t.size(dim);
        }
        return out;
      }
    }
  }
  std::vector<at::Tensor> cpu;
  for (const at::Tensor& t : tensors)
    cpu.push_back(t.to(at::kCPU));
  return at::cat(cpu, dim).to(
      first.defined() ? first.device() : at::Device(at::kCPU));
}

// ---------------------------------------------------------------- device bmm
// aten::bmm for the decode shape [B,1,K] @ [B,K,N]: one dispatch of
// kernels/gemv_f32_b_tk.cl, which is a GEMV per batch with `klen` as an
// ARGUMENT (a loop with a runtime trip count compiles here --
// kernels/loop_probe.cl).
//
// The indirect `meta` table exists because the only arithmetic this backend
// refuses is an integer divide by a runtime value, and mapping a wave's claim
// to (batch, strip) needs exactly that.  meta[claim] = (b << 16) | strip is
// built on the host, which is 4096 words at worst.

bool LaunchGemvF32B(
    const EwImage& img,
    uint64_t w_va,
    uint64_t x_va,
    uint64_t out_va,
    uint64_t meta_va,
    uint32_t ncol,
    uint32_t klen,
    uint32_t nclaim) {
  if (!img.loaded || img.version < 5 || img.arg_count != 8)
    return false;
  if (nclaim == 0 || nclaim > kGF32MaxClaim)
    return false;
  if (ncol == 0 || klen == 0)
    return false;
  BoCtx* cnt_bo = g_pool.alloc(64u << 10);
  if (cnt_bo == nullptr)
    return false;
  // Only bytes [1280, 2272) are read (cnt[320 + lane*8]); 4 KiB covers it and a
  // stale page would make the first claim start past the wave count.
  std::memset(cnt_bo->cpu, 0, 4u << 10);

  std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
  const uint64_t pts[5] = {w_va, x_va, out_va, meta_va, cnt_bo->va};
  const uint32_t scs[3] = {ncol, klen, nclaim};
  uint32_t pi = 0, si = 0;
  const uint32_t* hdr = img.header.data();
  for (uint32_t i = 0; i < img.arg_count; ++i) {
    const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                   off = hdr[14 + 4 * i + 2];
    if (off + size > kernarg.size())
      return false;
    if (kind == 1) {
      if (pi >= 5 || size != 8)
        return false;
      std::memcpy(kernarg.data() + off, &pts[pi++], 8);
    } else {
      if (si >= 3 || size != 4)
        return false;
      std::memcpy(kernarg.data() + off, &scs[si++], 4);
    }
  }
  // ABI 5 geometry: the ticket distributes the work, so groups = 1 and the grid
  // is one wave (32 items) per claim -- the same shape the GEMV and ew families
  // use.
  const uint32_t wg = 32;
  const uint32_t rec = img.kernarg_bytes - 100;
  WriteGemm32Record(kernarg.data(), rec, static_cast<uint64_t>(nclaim), 1u, wg);

  LaunchSpec spec;
  spec.drm_fd = g_pool.drm_fd;
  spec.prog_va =
      img.code_va + static_cast<uint64_t>(img.code_start_word) * 4ull;
  spec.sgpr = img.sgpr;
  spec.vgpr = img.vgpr;
  spec.lds = kEwLds;
  // LDS: a kernel whose accumulators land in LOCAL MEMORY instead of registers
  // needs the declaration to cover them, and 512 (kEwLds) is only enough for
  // the elementwise family, which uses none.  LGGPU_GF32_LDS probes that: with
  // the array-valued accumulators in kernels/gemv_f32_b_probe.cl, P7 read back
  // zeros with 512 B.
  if (Cfg().gf32_lds > 0)
    spec.lds = static_cast<uint32_t>(Cfg().gf32_lds);
  // NOT skipping the scratch here, unlike every other launcher in this file.
  // kcd/lggpu_kcd_launch.c:712-727 documents that the 128 KiB scratch is a
  // SHARED window whose previous contents stay visible, and that zeroing it
  // only at first init produced "nan / nan / 16.119" for the same launch.  This
  // kernel compiles to vgpr=127 -- the register ceiling -- so it very likely
  // spills, and a spilling kernel with skipped zeroing reads stale words: that
  // is exactly the signature measured on 2026-11-26 (rel=1.0 garbage, one
  // dispatch 277 ms and the next 16.6 ms, different before and after a reboot).
  // The 190 us the zeroing costs is the price of finding out whether the spill
  // is real; LGGPU_GF32_SM_ZERO=1 turns it back off.
  if (!Cfg().gf32_sm_zero)
    spec.skip_sm_zero = 0;
  spec.kernarg = kernarg.data();
  spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
  spec.grid[0] = nclaim * 32u;
  spec.grid[1] = 1;
  spec.grid[2] = 1;
  spec.wg[0] = wg;
  spec.wg[1] = 1;
  spec.wg[2] = 1;
  if (Cfg().selftest_gf32) {
    fprintf(
        stderr,
        "lggpu: GF32SELFTEST prog=0x%llx sgpr=%u vgpr=%u grid=%u,%u,%u wg=%u ncol=%u klen=%u "
        "nclaim=%u w=0x%llx x=0x%llx o=0x%llx meta=0x%llx\n",
        (unsigned long long)spec.prog_va,
        spec.sgpr,
        spec.vgpr,
        spec.grid[0],
        spec.grid[1],
        spec.grid[2],
        spec.wg[0],
        ncol,
        klen,
        nclaim,
        (unsigned long long)w_va,
        (unsigned long long)x_va,
        (unsigned long long)out_va,
        (unsigned long long)meta_va);
    g_pool.free_ctx(cnt_bo);
    return false;
  }
  const bool prof = Cfg().prof;
  const auto t0 = std::chrono::steady_clock::now();
  const int rc = lggpu_kcd_launch_run(&spec);
  g_pool.free_ctx(cnt_bo);
  if (prof) {
    fprintf(
        stderr,
        "lggpu: PROF bmm launch=%.1f us rc=%d ncol=%u klen=%u waves=%u\n",
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0)
            .count(),
        rc,
        ncol,
        klen,
        nclaim);
  }
  return rc == 0;
}

// Cost model, fitted to the attention measurements in G7-perf.md 24.3 (the
// fallback ran at 2.34 GB/s over its input bytes: 25 MB -> 10.7 ms) and to the
// wave law from section 10 (0.272 ms per chunk plus bytes/0.43 GB/s per wave,
// floor 9.5 GB/s in aggregate).
at::Tensor bmm_tensor(const at::Tensor& self, const at::Tensor& mat2) {
  const bool ok = Cfg().gf32_enable && self.is_lggpu() && mat2.is_lggpu() &&
      self.scalar_type() == at::kFloat && mat2.scalar_type() == at::kFloat &&
      self.dim() == 3 && mat2.dim() == 3 && self.is_contiguous() &&
      mat2.is_contiguous() && self.size(0) == mat2.size(0) &&
      self.size(2) == mat2.size(1) && self.size(1) == 1 && self.size(2) > 0 &&
      mat2.size(2) > 0;
  if (ok) {
    const int64_t nb = self.size(0), klen = self.size(2), ncol = mat2.size(2);
    // CL=4 -> 128 columns per wave (the image's 32 lanes x 4).
    const int64_t strip = 128;
    const int64_t nstrip = (ncol + strip - 1) / strip;
    const int64_t waves = nb * nstrip;
    const double wave_mb = static_cast<double>(strip) * klen * 4.0 / 1e6;
    const double chunk_mb =
        static_cast<double>(waves < 32 ? waves : 32) * wave_mb;
    const double dev_ms = std::ceil(static_cast<double>(waves) / 32.0) *
        std::max(0.272 + wave_mb * 2.33, chunk_mb * 0.105);
    const double fb_ms =
        static_cast<double>(nb) * klen * ncol * 4.0 / 1e6 * 0.427;
    // LGGPU_GF32_FORCE=1 takes the device path regardless of the model, so a
    // shape small enough to reason about (one batch, one strip, one wave) can
    // be checked directly -- a gated-off shape would silently exercise the host
    // path and the test would say "exact" about code that never ran
    // (G7-perf.md 26.3).
    const bool force = Cfg().gf32_force;
    if (waves > 0 && waves <= static_cast<int64_t>(kGF32MaxClaim) &&
        (force || dev_ms < 0.85 * fb_ms)) {
      const BoCtx* w = BoOf(mat2);
      const BoCtx* x = BoOf(self);
      at::Tensor out = at::empty({nb, 1, ncol}, self.options());
      const BoCtx* o = BoOf(out);
      // KMAX 8192 image: the loop bound is a LITERAL and the kernel exits at
      // `klen` with a break, so one image serves every reduction length up to
      // 8192 (the runtime-bound form compiles but misbehaves -- see the kernel
      // header). LGGPU_GF32_IMG overrides the image so a debug kernel with the
      // same signature can be swapped in without touching this path (see
      // kernels/gemv_f32_b_dbg.cl, G7-perf.md 30).
      const char* img_env = Cfg().gf32_img;
      const std::string gf32_default =
          lggpu_kernel_path("gemv_f32_b_c4_gid_tk.lgb");
      const EwImage* img = EwImageFor(
          img_env != nullptr && img_env[0] != '\0' ? img_env
                                                   : gf32_default.c_str());
      if (w != nullptr && x != nullptr && o != nullptr && img != nullptr) {
        BoCtx* meta = g_pool.alloc(static_cast<size_t>(waves) * 4u);
        if (meta != nullptr) {
          auto* mt = static_cast<uint32_t*>(meta->cpu);
          size_t n = 0;
          for (int64_t b = 0; b < nb; ++b) {
            for (int64_t s = 0; s < nstrip; ++s) {
              mt[n++] =
                  (static_cast<uint32_t>(b) << 16) | static_cast<uint32_t>(s);
            }
          }
          const bool launched = LaunchGemvF32B(
              *img,
              w->va + static_cast<uint64_t>(mat2.storage_offset()) * 4u,
              x->va + static_cast<uint64_t>(self.storage_offset()) * 4u,
              o->va + static_cast<uint64_t>(out.storage_offset()) * 4u,
              meta->va,
              static_cast<uint32_t>(ncol),
              static_cast<uint32_t>(klen),
              static_cast<uint32_t>(waves));
          g_pool.free_ctx(meta);
          if (launched)
            return out;
        }
      }
    }
  }
  if (self.is_lggpu() && mat2.is_lggpu() && self.scalar_type() == at::kFloat &&
      mat2.scalar_type() == at::kFloat && self.dim() == 3 && mat2.dim() == 3 &&
      self.size(0) == mat2.size(0) && self.size(2) == mat2.size(1) &&
      self.size(0) > 0 && self.size(1) > 0 && self.size(2) > 0 &&
      mat2.size(2) > 0 && !Cfg().no_alias) {
    const BoCtx* ab = BoOf(self);
    const BoCtx* bb = BoOf(mat2);
    const bool nonneg_a =
        self.stride(0) >= 0 && self.stride(1) >= 0 && self.stride(2) >= 0;
    const bool nonneg_b =
        mat2.stride(0) >= 0 && mat2.stride(1) >= 0 && mat2.stride(2) >= 0;
    if (ab != nullptr && ab->cpu != nullptr && bb != nullptr &&
        bb->cpu != nullptr && nonneg_a && nonneg_b) {
      at::Tensor out =
          at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
      const BoCtx* ob = BoOf(out);
      if (ob != nullptr && ob->cpu != nullptr) {
        LggpuSyncBeforeHostRead();
        auto alias3d = [](const at::Tensor& t, const BoCtx* b) {
          auto* ptr = static_cast<uint8_t*>(b->cpu) +
              t.storage_offset() * t.element_size();
          return at::from_blob(
              ptr,
              t.sizes(),
              t.strides(),
              [keep = t](void*) mutable { keep.reset(); },
              t.options().device(at::kCPU));
        };
        at::Tensor a_cpu = alias3d(self, ab);
        at::Tensor b_cpu = alias3d(mat2, bb);
        at::Tensor o_cpu = alias3d(out, ob);
        at::bmm_out(o_cpu, a_cpu, b_cpu);
        return out;
      }
    }
  }
  return at::bmm(self.to(at::kCPU), mat2.to(at::kCPU)).to(self.device());
}

// aten::index_select(dim 0) on a 2-D table: what nn.Embedding calls, and the
// single most expensive thing this backend was missing.  With no kernel the op
// took cpu_fallback, and cpu_fallback copies EVERY tensor argument to the host
// -- so a decode loop copied the whole embedding table once per token to fetch
// one row.  Measured (embed_bench.py, LG200 / cpu_fallback / no kernel):
//   vocab 151936 x hidden 1536  int8 (233 MB)  72.4 ms/token
//                               fp32 (933 MB) 277.1 ms/token
// against a 24.6 / 98.3 ms pure-copy ceiling.  That is comparable to the WHOLE
// 265 ms decode token (G7-perf.md 14).
//
// No device kernel is needed for the win, because on this machine a BO's CPU
// mapping IS its device memory: gathering rows is a memcpy into the output BO's
// mapping.  One decode row is 6 KB, i.e. microseconds, and the whole-table copy
// disappears.  The honest limit is stated rather than hidden: this is a
// host-side copy at ~1 GB/s, so a big gather (512 prefill rows x 1536 x 4 B = 3
// MB) costs ~3 ms where a device kernel reading the table at 9.5 GB/s would
// cost 0.3 ms -- still ~90x better than the fallback, and the kernel is the
// follow-up if prefill embeddings ever matter.
//
// Only the embedding shape is handled (2-D table, dim 0, contiguous, index
// int64); anything else takes the host path, where negative and out-of-range
// indices raise the same error the CPU kernel raises.
at::Tensor index_select_tensor(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index) {
  const bool ok = self.is_lggpu() && index.is_lggpu() && dim == 0 &&
      self.dim() == 2 && self.is_contiguous() && index.is_contiguous() &&
      index.scalar_type() == at::kLong && index.dim() == 1 &&
      self.size(0) > 0 && self.size(1) > 0;
  if (ok) {
    LggpuSyncBeforeHostRead();
    const int64_t rows = self.size(0), cols = self.size(1), n = index.numel();
    const int64_t es = self.element_size();
    const BoCtx* s = BoOf(self);
    const BoCtx* ix = BoOf(index);
    at::Tensor out = at::empty({n, cols}, self.options());
    const BoCtx* o = BoOf(out);
    if (s != nullptr && ix != nullptr && o != nullptr) {
      const uint8_t* src =
          static_cast<const uint8_t*>(s->cpu) + self.storage_offset() * es;
      const int64_t* ids = reinterpret_cast<const int64_t*>(
          static_cast<const uint8_t*>(ix->cpu) +
          index.storage_offset() * index.element_size());
      uint8_t* dst = static_cast<uint8_t*>(o->cpu) + out.storage_offset() * es;
      const size_t row_bytes =
          static_cast<size_t>(cols) * static_cast<size_t>(es);
      bool in_range = true;
      for (int64_t i = 0; i < n && in_range; ++i) {
        const int64_t r = ids[i];
        if (r < 0 || r >= rows) {
          in_range = false; // let the host path raise the error PyTorch raises
          break;
        }
        std::memcpy(
            dst + static_cast<size_t>(i) * row_bytes,
            src + static_cast<size_t>(r) * row_bytes,
            row_bytes);
      }
      if (in_range)
        return out;
    }
  }
  return at::index_select(self.to(at::kCPU), dim, index.to(at::kCPU))
      .to(self.device());
}

} // namespace at::native::lggpu
