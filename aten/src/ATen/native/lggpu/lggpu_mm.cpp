// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: mm.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include "lggpu_backend.h"

namespace at::native::lggpu {

// ---------------------------------------------------------------- device int8
// mm Second device op: torch._int_mm (int8 x int8 -> int32), the operator the
// quantised paths use, and the one this workspace has kernel expertise for.
// The kernel is ours (kernels/mm_i8.cl): 2D grid, one work-item per output
// element, K unrolled with a compile-time trip count because this backend
// rejects variable-divisor division and divergent control flow.

MmImage g_mm;
MmImage g_w8;

bool LoadMmFrom(const char* path, MmImage& img) {
  if (img.loaded)
    return true;
  std::vector<uint8_t> bytes;
  std::string source;
  if (!lggpu_read_kernel_image(path, &bytes, &source)) {
    fprintf(stderr, "lggpu: cannot open mm image %s\n", path);
    return false;
  }
  if (bytes.size() > (1u << 20)) {
    // Silent before: a file that opens but cannot be sized (or is too big) made
    // every caller fall through to the host path with no diagnostic at all,
    // which is indistinguishable from "the device arm is slow".
    fprintf(
        stderr,
        "lggpu: mm image %s has a bad size (%zu bytes)\n",
        path,
        bytes.size());
    return false;
  }
  const uint32_t* w = reinterpret_cast<const uint32_t*>(bytes.data());
  if (w[0] != 0x4c47434cu || w[2] != bytes.size()) {
    fprintf(stderr, "lggpu: mm image %s has a bad header\n", path);
    return false;
  }
  BoCtx* ctx = g_pool.alloc(bytes.size());
  if (ctx == nullptr) {
    fprintf(
        stderr,
        "lggpu: no BO for mm image %s (%zu bytes)\n",
        path,
        bytes.size());
    return false;
  }
  std::memcpy(ctx->cpu, bytes.data(), bytes.size());
  img.loaded = true;
  img.version = w[1];
  img.arg_count = w[4];
  img.kernarg_bytes = w[6];
  img.vgpr = w[7];
  img.sgpr = w[8];
  img.insn_bytes = w[11];
  img.code_start_word = 14 + 4 * w[4] + 2 * w[5];
  img.code_va = ctx->va;
  img.code_bo = ctx;
  img.slot_code_bo[0] = ctx;
  img.header.assign(w, w + img.code_start_word);
  img.raw_bytes = std::move(bytes);
  fprintf(
      stderr,
      "lggpu: mm image loaded: %s va=0x%llx kernarg=%u sgpr=%u vgpr=%u args=%u insn=%u\n",
      path,
      (unsigned long long)img.code_va,
      img.kernarg_bytes,
      img.sgpr,
      img.vgpr,
      img.arg_count,
      img.insn_bytes);
  return true;
}

BoCtx* MmImageSlotBo(const MmImage& img_in, unsigned slot) {
  const unsigned s = slot % LGGPU_KCD_RING_SLOTS;
  // ABI 6 images read the kernarg base from s6:s7, so the one code BO serves
  // every slot: there is no compiled-in address to patch and no per-slot copy
  // to make. Measured on the board, slots 0..7 of one unpatched ABI 6 image all
  // wrote the same result
  // (loonggpu-re/journal/lg200/abi6-phase1-dynamic-kernarg-20261128.md).
  if (img_in.version >= 6 || s == 0u || img_in.raw_bytes.empty()) {
    if (Cfg().trace_slot)
      fprintf(
          stderr,
          "lggpu: slot %u image version %u uses the shared code BO"
          " (no patch, no per-slot copy)\n",
          s,
          img_in.version);
    return img_in.code_bo;
  }
  MmImage& img = const_cast<MmImage&>(img_in);
  if (img.slot_code_bo[s] != nullptr)
    return img.slot_code_bo[s];
  BoCtx* bo = g_pool.alloc(img.raw_bytes.size());
  if (bo == nullptr)
    return nullptr;
  std::memcpy(bo->cpu, img.raw_bytes.data(), img.raw_bytes.size());
  const uint64_t slot_karg_va = lggpu_kcd_launch_karg_va_slot(s);
  if ((slot_karg_va >> 32) == 7ull) {
    uint32_t* code = static_cast<uint32_t*>(bo->cpu) + img.code_start_word;
    const uint32_t n_words = img.insn_bytes / 4u;
    const uint32_t scan =
        (img.arg_count <= 8u) ? std::min<uint32_t>(n_words, 128u) : n_words;
    for (uint32_t i = 0; i + 1 < scan; ++i) {
      const uint32_t v = code[i];
      const bool in_karg_range = (img.arg_count <= 8u)
          ? (v >= 0x10800u && v < 0x11000u)
          : (v >= 0x10800u && v < 0x10900u);
      if (in_karg_range && (code[i + 1] & 0xffff00ffu) == 0x50680000u &&
          (img.arg_count <= 8u || i < 260u ||
           (i + 2u < n_words && code[i + 2u] == 0x40001400u))) {
        code[i] = static_cast<uint32_t>(
            (slot_karg_va + 0x800ull + (v - 0x10800u)) & 0xffffffffull);
      }
    }
  }
  __sync_synchronize();
  img.slot_code_bo[s] = bo;
  return bo;
}

bool LaunchMmImage(
    MmImage& img,
    const uint64_t* vas,
    uint32_t nvas,
    int64_t items) {
  if (!img.loaded || img.version < 5 || img.kernarg_bytes < 100)
    return false;
  if (img.arg_count != nvas)
    return false;
  std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
  const uint32_t* hdr = img.header.data();
  for (uint32_t i = 0; i < img.arg_count; ++i) {
    const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                   off = hdr[14 + 4 * i + 2];
    if (kind != 1 || size != 8 || off + 8 > kernarg.size())
      return false;
    std::memcpy(kernarg.data() + off, &vas[i], 8);
  }
  // Flat 1-D grid: one work-item per output element.  The kernels derive
  // row = gid >> 6 and col = gid & 63 from compile-time constants (the backend
  // rejects variable-divisor division and divergent control flow), and the
  // launcher refuses a 2-D grid, so N and K are fixed at 64 for these images.
  const uint32_t n_items = static_cast<uint32_t>(items);
  const uint32_t groups = n_items / 32u;
  const uint32_t rec = img.kernarg_bytes - 100;
  WriteGemm32Record(kernarg.data(), rec, n_items, groups, 32);

  LaunchSpec spec;
  spec.drm_fd = g_pool.drm_fd;
  spec.prog_va =
      img.code_va + static_cast<uint64_t>(img.code_start_word) * 4ull;
  spec.sgpr = img.sgpr;
  spec.vgpr = img.vgpr;
  spec.lds = kEwLds;
  // The compiler's spill area starts at 0x1000 and grows 512 bytes per slot, so
  // a kernel that spills more than a couple of slots writes far above the 512
  // declared here.  The declaration is what divides the CU's shared memory
  // between resident work-groups, so under-declaring lets one group's spill
  // writes land in another group's window: the result is wrong,
  // non-deterministic, and carries no fault. This knob measures that; the fix
  // is to declare the footprint the compiler knows.
  if (Cfg().lds > 0)
    spec.lds = static_cast<uint32_t>(Cfg().lds);
  // kernels/mm_i8.cl and mm_w8_f32.cl declare no local memory (see the flag in
  // kcd/lggpu_kcd_launch.h): skip the per-dispatch 128 KiB scratch memset.
  spec.skip_sm_zero = 1;
  spec.kernarg = kernarg.data();
  spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
  // Same squared-work bug as LaunchEwAdd: the record says groups = items/32 and
  // the compiled loop walks all of them from every launched wave, so the naive
  // mm image did (items/32)^2 group executions.  One wave is what the record
  // describes; LGGPU_EW_ALL_WAVES=1 restores the old shape (G7-perf.md).
  spec.grid[0] = !Cfg().ew_all_waves ? 32u : n_items;
  const int rc = launch_submit_or_run(&spec);
  if (rc != 0) {
    fprintf(stderr, "lggpu: mm launch rc=%d (items=%u)\n", rc, n_items);
    return false;
  }
  // Asynchronous submission has to be paired with a wait before the caller
  // reads the output BO or the next launch reuses the slot; the ring exists so
  // that a wait for one slot overlaps the work of another.  Until this was
  // added the mm path only ever took the synchronous route.
  if (async_submit_mode()) {
    unsigned slot = 0;
    if (Cfg().slot >= 0 && Cfg().slot < LGGPU_KCD_RING_SLOTS)
      slot = static_cast<unsigned>(Cfg().slot);
    const int wrc = lggpu_kcd_launch_wait_slot(slot);
    if (wrc != 0) {
      fprintf(
          stderr,
          "lggpu: mm wait slot %u rc=%d (items=%u)\n",
          slot,
          wrc,
          n_items);
      return false;
    }
  }
  return true;
}

bool LoadMm() {
  const char* path = Cfg().mm_image;
  std::string def_path;
  if (path == nullptr || path[0] == '\0') {
    def_path = lggpu_kernel_path("mm_i8.lgb");
    path = def_path.c_str();
  }
  return LoadMmFrom(path, g_mm);
}

bool LaunchMm(
    int64_t m,
    int64_t n,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t c_va) {
  const uint64_t vas[3] = {a_va, b_va, c_va};
  return LaunchMmImage(g_mm, vas, 3, m * n);
}

bool LoadW8() {
  const char* path = Cfg().w8_image;
  std::string def_path;
  if (path == nullptr || path[0] == '\0') {
    def_path = lggpu_kernel_path("mm_w8_f32.lgb");
    path = def_path.c_str();
  }
  return LoadMmFrom(path, g_w8);
}

bool LaunchW8(
    int64_t m,
    int64_t n,
    uint64_t a_va,
    uint64_t w_va,
    uint64_t c_va,
    uint64_t s_va) {
  const uint64_t vas[4] = {a_va, w_va, c_va, s_va};
  return LaunchMmImage(g_w8, vas, 4, m * n);
}

// `lda` is A's row stride in floats (0 = k).  It exists for K-splitting: a
// Linear with in_features 4096 or 8960 has to be fed to the tile kernel in
// chunks, and a chunk of a row-major [m][k] tensor is a sub-range of each row,
// which only the stride tells the packer about.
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
bool prefill_mma_enabled();
bool LaunchFGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    const float* b,
    float* c,
    int64_t lda);
bool LaunchGemv7BatchAsync(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_base,
    const float* a_base,
    const float* s_base,
    float* o_base,
    uint64_t scale_va,
    uint64_t y_va);
bool device_preferred_fp32_gemm(int64_t m, int64_t k, int64_t n);
bool LaunchGemv1(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va,
    uint64_t y_va);
// v7 is the provider-shaped GEMV (one lane per output column, broadcast X, SoA
// weights); LaunchGemv1 falls through to the older row-cooperative kernel when
// this returns false.
bool LaunchGemv7(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y);
bool device_preferred_gemv1(int64_t n, int64_t k);

// aten::mm on the device.  Until this existed the backend had no register for
// the most common fp32 operator in PyTorch, so ANY non-int8 model fell back to
// the host -- and a fallback is not just the host multiply: it copies both
// operands down and the result up, which for 1024^3 is 12 MB of round trip
// (~14 ms at 0.85 GB/s) on top of the host's own 305 ms.
//
// The kernel is the fp32 tile family that _weight_int8pack_mm's fast path
// already uses, so nothing here is new: LaunchFGemm32 measured maxabs 0 at
// 256x1024x256 (5.11 ms against the CPU's 19.45), 1024^3 (44.5 vs 305.3) and
// 1024x1792x1024 (76.4 vs 549.7).  What is new is only the wiring, and the
// gate: the tile family needs whole 64-blocks in both output dimensions and a K
// inside a compiled tier, and device_preferred_fp32_gemm keeps the shapes where
// a dispatch costs more than the multiply on the host. Cache transposed fp32
// nn.Linear weights (mat2 = weight.t()) so ViT/BERT/encoder layers do not
// re-transpose 16 MB weight matrices on every forward pass. Automatically
// invalidated in InvalidateGemv7PacksForBo when the source BO is freed.
Fp32TpCache g_fp32_tp_cache;

at::Tensor mm_tensor(const at::Tensor& self, const at::Tensor& mat2) {
  // mat2 may be a TRANSPOSED view, and for nn.Linear it always is: at::linear
  // calls addmm(bias, input, weight.t()), so a contiguous-only gate would leave
  // every Linear layer on the host -- which is exactly what the first version
  // of this function did.  A [k,n] view with strides (1,k) is the transpose of
  // a contiguous [n,k], which is what a tile kernel wants anyway, so it is
  // accepted and repacked on the host once per call.
  const bool b_contig = mat2.is_contiguous();
  const bool b_transposed = !b_contig && mat2.dim() == 2 &&
      mat2.stride(0) == 1 && mat2.stride(1) == mat2.size(0);
  const bool ok = self.is_lggpu() && mat2.is_lggpu() &&
      self.scalar_type() == at::kFloat && mat2.scalar_type() == at::kFloat &&
      self.dim() == 2 && mat2.dim() == 2 && self.is_contiguous() &&
      (b_contig || b_transposed) && self.size(1) == mat2.size(0) &&
      self.size(0) > 0 && mat2.size(1) > 0;
  if (ok) {
    const int64_t m = self.size(0), k = self.size(1), n = mat2.size(1);
    // The pack caches key on the weight's address; an in-place update keeps it.
    NoteWeightVersion(mat2.data_ptr(), LggpuTensorVersion(mat2));
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t n_pad = ((n + 63) / 64) * 64;
    if (m >= 64 && n >= 64 && device_preferred_fp32_gemm(m_pad, k, n_pad)) {
      const BoCtx* a = BoOf(self);
      const BoCtx* b = BoOf(mat2);
      at::Tensor out = at::empty({m, n}, self.options());
      const BoCtx* o = BoOf(out);
      if (a != nullptr && b != nullptr && o != nullptr) {
        // storage_offset is honoured here even though the GEMV path still
        // ignores it: this is new code, and a column view of a device tensor is
        // exactly the case that would read the wrong columns silently.
        const float* ap =
            static_cast<const float*>(a->cpu) + self.storage_offset();
        const float* bp =
            static_cast<const float*>(b->cpu) + mat2.storage_offset();
        float* cp = static_cast<float*>(o->cpu) + out.storage_offset();
        const float* b_use = bp;
        if (b_transposed) {
          b_use = g_fp32_tp_cache.get(bp, k, n);
        }
        const int64_t rows32 = m_pad / 32;
        const int64_t cols64 = n_pad / 64;
        if (k <= 2048 && rows32 * cols64 <= 2048) {
          if (LaunchFGemm32(m, n, k, ap, b_use, cp, 0))
            return out;
        } else {
          // K split and/or N tile: fgemm32 tiers top out at K=2048 and 2048
          // blocks. Tile N so rows32 * (nc_pad/64) <= 1024 and chunk K by 2048.
          const int64_t max_nb = std::max<int64_t>(1, 1024 / rows32);
          const int64_t n_tile_max = max_nb * 64;
          thread_local std::vector<float> b_tile, acc, tmp;
          bool all_ok = true;
          for (int64_t n0 = 0; n0 < n && all_ok; n0 += n_tile_max) {
            const int64_t nc = std::min(n_tile_max, n - n0);
            const bool multi_k = (k > 2048);
            const size_t elems = static_cast<size_t>(m) * nc;
            if (multi_k) {
              acc.resize(elems);
              tmp.resize(elems);
            } else if (n0 > 0 || nc < n) {
              tmp.resize(elems);
            }
            for (int64_t k0 = 0; k0 < k; k0 += 2048) {
              const int64_t kc = std::min<int64_t>(2048, k - k0);
              const float* b_ptr = b_use + k0 * n;
              if (n0 > 0 || nc < n) {
                b_tile.resize(static_cast<size_t>(kc) * nc);
                for (int64_t kk = 0; kk < kc; ++kk) {
                  std::memcpy(
                      b_tile.data() + kk * nc,
                      b_use + (k0 + kk) * n + n0,
                      static_cast<size_t>(nc) * 4u);
                }
                b_ptr = b_tile.data();
              }
              float* dst_c = (!multi_k && n0 == 0 && nc == n)
                  ? cp
                  : ((multi_k && k0 == 0) ? acc.data() : tmp.data());
              if (!LaunchFGemm32(m, nc, kc, ap + k0, b_ptr, dst_c, k)) {
                all_ok = false;
                break;
              }
              if (multi_k && k0 > 0) {
                at::native::lsx_add_inplace_f32(
                    acc.data(), tmp.data(), static_cast<int64_t>(elems));
              }
            }
            if (all_ok && (multi_k || n0 > 0 || nc < n)) {
              const float* src_c = multi_k ? acc.data() : tmp.data();
              for (int64_t r = 0; r < m; ++r) {
                std::memcpy(
                    cp + r * n + n0,
                    src_c + r * nc,
                    static_cast<size_t>(nc) * 4u);
              }
            }
          }
          if (all_ok)
            return out;
        }
      }
    }
  }
  // Same shape of fallback as the other ops: correct everywhere, and the device
  // arm above is the optimisation rather than the definition.
  return at::mm(self.to(at::kCPU), mat2.to(at::kCPU)).to(self.device());
}

// aten::addmm, i.e. what every nn.Linear with a bias calls.  The multiply is
// the same device path as mm; the bias is added over the output BO's CPU
// mapping instead of through the elementwise op, because a row-broadcast add
// would otherwise fall back to the host and copy the whole [m,n] result twice
// -- 8 MB for 1024^2, which is more than the GEMM's own copyback.
//
// Only the Linear form is accepted (beta = alpha = 1, bias a vector of n or a
// full [m,n] matrix); anything else takes the host path, where beta/alpha are
// defined exactly.
at::Tensor addmm_tensor(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha) {
  const bool simple = beta.toDouble() == 1.0 && alpha.toDouble() == 1.0;
  if (simple && self.is_lggpu() && mat1.is_lggpu() && mat2.is_lggpu() &&
      self.scalar_type() == at::kFloat && mat1.scalar_type() == at::kFloat &&
      mat2.scalar_type() == at::kFloat && self.is_contiguous() &&
      self.dim() <= 2 && mat1.dim() == 2 && mat2.dim() == 2) {
    const int64_t m = mat1.size(0), n = mat2.size(1);
    // Shapes, not element counts: a [n, m] bias has the same numel as [m, n]
    // and used to be accepted, then read flat.  The float* aliasing below also
    // assumes a fp32 product, which is why the two dtypes are checked above.
    const bool bias_row = self.dim() == 1 && self.size(0) == n;
    const bool bias_full =
        self.dim() == 2 && self.size(0) == m && self.size(1) == n;
    if (bias_row || bias_full) {
      at::Tensor out = at::mm(mat1, mat2);
      // The bias add below writes the product's host mapping; under async the
      // dispatch that produced it may still be running.
      LggpuSyncBeforeHostRead();
      const BoCtx* o = BoOf(out);
      const BoCtx* bp = BoOf(self);
      // out came from mm: either the device kernel wrote it, or mm's own host
      // fallback produced it device-side.  Either way its mapping is
      // consistent.
      if (o != nullptr && bp != nullptr) {
        float* cp = static_cast<float*>(o->cpu) + out.storage_offset();
        const float* bias =
            static_cast<const float*>(bp->cpu) + self.storage_offset();
        if (bias_full) {
          at::native::lsx_add_inplace_f32(cp, bias, m * n);
        } else {
          AddBiasRowsInPlace(cp, bias, m, n);
        }
        return out;
      }
    }
  }
  return at::addmm(
             self.to(at::kCPU),
             mat1.to(at::kCPU),
             mat2.to(at::kCPU),
             beta,
             alpha)
      .to(self.device());
}

at::Tensor weight_int8pack_mm_bias_tensor(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scales,
    const std::optional<at::Tensor>& bias_opt) {
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool bias_ok = !has_bias ||
      (bias_opt->is_lggpu() && bias_opt->scalar_type() == at::kFloat &&
       bias_opt->is_contiguous() && bias_opt->dim() == 1 &&
       bias_opt->size(0) == mat2.size(0));
  bool ok = self.is_lggpu() && mat2.is_lggpu() && scales.is_lggpu() &&
      bias_ok && self.scalar_type() == at::kFloat &&
      mat2.scalar_type() == at::kChar && scales.scalar_type() == at::kFloat &&
      self.is_contiguous() && mat2.is_contiguous() && scales.is_contiguous() &&
      self.dim() == 2 && mat2.dim() == 2 && self.size(1) == mat2.size(1) &&
      self.size(0) > 0 && mat2.size(0) > 0 && scales.numel() == mat2.size(0);
  if (ok) {
    const int64_t m = self.size(0), k = self.size(1), n = mat2.size(0);
    // Same address-keyed caches as mm_tensor: drop the entries for this weight
    // (and for its per-column scale, which is part of the packed identity) if
    // either was rewritten in place since the last pack.
    NoteWeightVersion(mat2.data_ptr(), LggpuTensorVersion(mat2));
    NoteWeightVersion(scales.data_ptr(), LggpuTensorVersion(scales));
    at::Tensor out = at::empty({m, n}, self.options());
    const BoCtx* a = BoOf(self);
    const BoCtx* w = BoOf(mat2);
    const BoCtx* o = BoOf(out);
    const BoCtx* s = BoOf(scales);
    const BoCtx* b = has_bias ? BoOf(*bias_opt) : nullptr;
    if (a != nullptr && w != nullptr && o != nullptr && s != nullptr &&
        (!has_bias || b != nullptr)) {
      const float* b_base = has_bias
          ? static_cast<const float*>(b->cpu) + bias_opt->storage_offset()
          : nullptr;
      // Element offsets, not just base pointers.  The device paths below walk
      // these buffers directly, and a ROW-SLICED weight (a view with
      // storage_offset) is a legal contiguous tensor: without the offset the
      // kernel silently reads rows 0..n-1 instead of the view's rows.  Found by
      // op_sweep.py's "weight row-view" case on 2026-11-26 (rel 1.26), which is
      // exactly the landmine G7-perf.md 12 flagged as unfixed.
      const int8_t* w_base =
          static_cast<const int8_t*>(w->cpu) + mat2.storage_offset();
      const float* s_base =
          static_cast<const float*>(s->cpu) + scales.storage_offset();
      const float* a_base =
          static_cast<const float*>(a->cpu) + self.storage_offset();
      float* o_base = static_cast<float*>(o->cpu) + out.storage_offset();
      // Fast path: the fp32 tile family.  _weight_int8pack_mm is
      // (x @ w.T) * scale with a per-column scale, so folding the scale into
      // the dequantised, transposed B gives the same result in one pass:
      // B[k][n] = float(w[n][k]) * scale[n].
      // Opt-in until the fp32 tile path is both correct and faster than the CPU
      // at the shapes this op is used on.  Status measured today: correct at
      // 64x1024x64 / 256x1024x256 / 1024^3 with the W=1 groupid image, but
      // 0.55x of the CPU at 1024^3, and a re-deployed image of the same build
      // dumped core in a fresh process -- so the default stays on the host path
      // and the device arm is one environment variable away. Decode shape
      // first: at m = 1 the tile GEMM pads the row count to 64 and does 64x the
      // work, so the streaming GEMV kernel (one work-item per row) is the right
      // device shape.  It reads each weight byte exactly once, which is the
      // whole budget for a decode token. Decode means m == 1: the kernel writes
      // ONE row of raw dots and the launcher applies the per-column scale, so
      // any m > 1 would return rows 1..m-1 untouched (at::empty) -- a wrong
      // answer, not a slow one.  The criterion below is shape-based and knows
      // nothing about m, so the gate belongs here.  (Found 2026-11-26 wiring
      // the default; no test covered 1 < m < 64 for this op.)
      const uint64_t s_va = !s->vram_suballoc
          ? (s->va + static_cast<uint64_t>(scales.storage_offset()) * 4u)
          : 0ull;
      const uint64_t o_va = !o->vram_suballoc
          ? (o->va + static_cast<uint64_t>(out.storage_offset()) * 4u)
          : 0ull;
      if (m == 1 && device_preferred_gemv1(n, k)) {
        if (LaunchGemv1(n, k, w_base, a_base, s_base, o_base, s_va, o_va)) {
          if (b_base != nullptr) {
            LggpuSyncBeforeHostRead();
            AddBiasRowsInPlace(o_base, b_base, 1, n);
          }
          return out;
        }
      } else if (
          m >= 2 && (m <= 8 || (m <= 63 && !prefill_mma_enabled())) &&
          device_preferred_gemv1(n, k)) {
        if (async_ring_enabled() &&
            LaunchGemv7BatchAsync(
                m, n, k, w_base, a_base, s_base, o_base, s_va, o_va)) {
          if (b_base != nullptr) {
            LggpuSyncBeforeHostRead();
            AddBiasRowsInPlace(o_base, b_base, m, n);
          }
          return out;
        }
        bool all_ok = true;
        for (int64_t r = 0; r < m; ++r) {
          const uint64_t row_ova = o_va
              ? (o_va +
                 static_cast<uint64_t>(r) * static_cast<uint64_t>(n) * 4u)
              : 0ull;
          if (!LaunchGemv1(
                  n,
                  k,
                  w_base,
                  a_base + r * k,
                  s_base,
                  o_base + r * n,
                  s_va,
                  row_ova)) {
            all_ok = false;
            break;
          }
        }
        if (all_ok) {
          if (b_base != nullptr) {
            LggpuSyncBeforeHostRead();
            AddBiasRowsInPlace(o_base, b_base, m, n);
          }
          return out;
        }
      }
      // If this weight was packed in place for m=1 decode, its BO holds the
      // GEMV permutation rather than [n][k] row-major.  Restore it once into a
      // host buffer before any prefill or CPU fallback path reads it, while
      // keying g_gemm32_b_cache on w_base so the packed B tile stays stable.
      at::Tensor mat2_unpacked;
      const int8_t* w_rowmajor = w_base;
      const auto ensure_rowmajor = [&]() -> const int8_t* {
        if (mat2_unpacked.defined())
          return w_rowmajor;
        const auto in_place = g_inplace.find(mat2.data_ptr());
        if (in_place != g_inplace.end() &&
            in_place->second.size >=
                static_cast<uint64_t>(n) * static_cast<uint64_t>(k)) {
          mat2_unpacked = at::empty({n, k}, mat2.options().device(at::kCPU));
          const uint8_t* packed =
              static_cast<const uint8_t*>(in_place->second.cpu);
          if (Cfg().gemv_u4)
            UnpackGemv7U4(packed, n, k, mat2_unpacked.data_ptr<int8_t>());
          else
            UnpackGemv7(packed, n, k, mat2_unpacked.data_ptr<int8_t>());
          w_rowmajor = mat2_unpacked.data_ptr<int8_t>();
        }
        return w_rowmajor;
      };
      // Turbo INT8 MMA prefill (dynamic per-row int8 activation quantization +
      // K-chunked & N-tiled gemm32_k*.lgb with cached packed B): opt-in via
      // set_prefill_mma(True) or LGGPU_TORCH_PREFILL_MMA=1 so default
      // _weight_int8pack_mm stays fp32-exact (rel<1e-4).
      if (m >= 9 && k >= 128 && n >= 64 && prefill_mma_enabled()) {
        if (LaunchGemm32PrefillOut(
                m,
                n,
                k,
                a_base,
                ensure_rowmajor(),
                s_base,
                o_base,
                b_base,
                o_va,
                w_base)) {
          return out;
        }
      }
      // Exact FP32-activation prefill via OpenMP dequant-transpose + K-chunked
      // & N-tiled LaunchFGemm32: handles arbitrary m >= 64, arbitrary k
      // (including down_proj k=8960), and wide n (including lm_head n=151936)
      // with fp32 exactness (rel ~ 1e-6).
      const int64_t m_pad = ((m + 63) / 64) * 64;
      const int64_t n_pad = ((n + 63) / 64) * 64;
      if (m >= 64 && n >= 64 && k > 0 &&
          device_preferred_fp32_gemm(m_pad, k, n_pad)) {
        const int8_t* w_rm = ensure_rowmajor();
        const int64_t rows32 = m_pad / 32;
        const int64_t max_nb = std::max<int64_t>(1, 1024 / rows32);
        const int64_t n_tile_max = max_nb * 64;
        thread_local std::vector<float> bbuf, acc, tmp;
        bool all_ok = true;
        for (int64_t n0 = 0; n0 < n && all_ok; n0 += n_tile_max) {
          const int64_t nc = std::min(n_tile_max, n - n0);
          const bool multi_k = (k > 2048);
          const size_t elems = static_cast<size_t>(m) * nc;
          if (multi_k) {
            acc.resize(elems);
            tmp.resize(elems);
          } else if (n0 > 0 || nc < n) {
            tmp.resize(elems);
          }
          for (int64_t k0 = 0; k0 < k; k0 += 2048) {
            const int64_t kc = std::min<int64_t>(2048, k - k0);
            bbuf.resize(static_cast<size_t>(kc) * nc);
            lggpu_uma_dequant_tp_i8_f32(
                w_rm, s_base, bbuf.data(), k, k0, kc, n0, nc);
            float* dst_c = (!multi_k && n0 == 0 && nc == n)
                ? o_base
                : ((multi_k && k0 == 0) ? acc.data() : tmp.data());
            if (!LaunchFGemm32(m, nc, kc, a_base + k0, bbuf.data(), dst_c, k)) {
              all_ok = false;
              break;
            }
            if (multi_k && k0 > 0) {
              at::native::lsx_add_inplace_f32(
                  acc.data(), tmp.data(), static_cast<int64_t>(elems));
            }
          }
          if (all_ok && (multi_k || n0 > 0 || nc < n)) {
            const float* src_c = multi_k ? acc.data() : tmp.data();
            for (int64_t r = 0; r < m; ++r) {
              std::memcpy(
                  o_base + r * n + n0,
                  src_c + r * nc,
                  static_cast<size_t>(nc) * 4u);
            }
          }
        }
        if (all_ok) {
          if (b_base != nullptr) {
            LggpuSyncBeforeHostRead();
            AddBiasRowsInPlace(o_base, b_base, m, n);
          }
          return out;
        }
      }
      // The naive one-element-per-item kernel is only for k = n = 64, and it
      // costs ~27 ms there (measured) against 0.082 ms of host work -- so it is
      // gated by the same criterion, which keeps every small shape on the host.
      if (device_preferred_fp32_gemm(m, k, n) && k == kMmK && n == 64 &&
          LoadW8() &&
          LaunchW8(
              m,
              64,
              a->va + static_cast<uint64_t>(self.storage_offset()) * 4u,
              w->va + static_cast<uint64_t>(mat2.storage_offset()),
              o->va + static_cast<uint64_t>(out.storage_offset()) * 4u,
              s->va + static_cast<uint64_t>(scales.storage_offset()) * 4u)) {
        if (b_base != nullptr) {
          LggpuSyncBeforeHostRead();
          AddBiasRowsInPlace(o_base, b_base, m, 64);
        }
        return out;
      }
      // All inputs and `out` already have UMA host aliases: run LSX w8a32 GEMM
      // directly into `o_base` so shapes declined by the device (e.g. narrow
      // n=32 projections) avoid discarding `out` and re-copying to a second BO.
      const int8_t* w_rm = ensure_rowmajor();
      LggpuSyncBeforeHostRead();
      at::native::lsx_w8a32_mm_f32(a_base, w_rm, s_base, o_base, m, n, k);
      if (b_base != nullptr) {
        AddBiasRowsInPlace(o_base, b_base, m, n);
      }
      return out;
    }
  }
  // Inputs are contiguous (see `ok`), so the CPU side aliases the BO instead of
  // copying it: at 0.23 ms/MB that copy was the whole remaining gap to the CPU
  // reference (STATUS G7 round 1).  Only the m*n*4 output is copied back.
  //
  // EXCEPT when the caller handed this weight over with pack_in_place_(): its
  // BO then holds the GEMV packed permutation, not [n][k] row-major, so
  // aliasing it here would read packed words as plain int8.  That path is
  // exactly the m >= 2 one (a prompt longer than one token), which is how a 3B
  // W8 run produced fluent-looking garbage.  Restore the layout into a HOST
  // buffer for this call and leave the packed BO alone: re-packing a layer is a
  // full pass over it, so unpacking the ONE weight that needs it is cheaper
  // than dropping in-place packing model-wide.
  const at::Tensor self_cpu = self.is_cpu() ? self : cpu_alias(self);
  at::Tensor mat2_cpu;
  const int64_t n_fb = mat2.size(0), k_fb = mat2.size(1);
  const auto in_place = g_inplace.find(mat2.data_ptr());
  if (in_place != g_inplace.end() &&
      in_place->second.size >=
          static_cast<uint64_t>(n_fb) * static_cast<uint64_t>(k_fb)) {
    mat2_cpu = at::empty({n_fb, k_fb}, mat2.options().device(at::kCPU));
    const uint8_t* packed = static_cast<const uint8_t*>(in_place->second.cpu);
    if (Cfg().gemv_u4)
      UnpackGemv7U4(packed, n_fb, k_fb, mat2_cpu.data_ptr<int8_t>());
    else
      UnpackGemv7(packed, n_fb, k_fb, mat2_cpu.data_ptr<int8_t>());
  } else {
    mat2_cpu = mat2.is_cpu() ? mat2 : cpu_alias(mat2);
  }
  const at::Tensor scales_cpu = scales.is_cpu() ? scales : cpu_alias(scales);
  at::Tensor out = at::_weight_int8pack_mm(self_cpu, mat2_cpu, scales_cpu);
  if (has_bias) {
    out.add_(bias_opt->is_cpu() ? *bias_opt : cpu_alias(*bias_opt));
  }
  return self.is_cpu() ? out : out.to(self.device());
}

at::Tensor weight_int8pack_mm_tensor(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scales) {
  return weight_int8pack_mm_bias_tensor(self, mat2, scales, std::nullopt);
}

// Defined below: the tile+ticket fast paths and the break-even criterion.
bool LaunchGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a,
    const int8_t* b,
    int32_t* c);
// `lda` is A's row stride in floats (0 = k).  It exists for K-splitting: a
// Linear with in_features 4096 or 8960 has to be fed to the tile kernel in
// chunks, and a chunk of a row-major [m][k] tensor is a sub-range of each row,
// which only the stride tells the packer about.
bool LaunchFGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    const float* b,
    float* c,
    int64_t lda);
bool device_preferred_int8_gemm(int64_t m, int64_t k, int64_t n);
bool device_preferred_fp32_gemm(int64_t m, int64_t k, int64_t n);

at::Tensor int_mm_tensor(const at::Tensor& self, const at::Tensor& mat2) {
  bool ok = self.is_lggpu() && mat2.is_lggpu() &&
      self.scalar_type() == at::kChar && mat2.scalar_type() == at::kChar &&
      self.is_contiguous() && mat2.is_contiguous() && self.dim() == 2 &&
      mat2.dim() == 2 && self.size(1) == mat2.size(0) && self.size(0) > 0 &&
      mat2.size(1) > 0;
  if (ok) {
    const int64_t m = self.size(0), n = mat2.size(1), k = self.size(1);
    // The output is allocated ONLY when a device path will run.  It used to be
    // allocated before the criterion was consulted, which meant every fallback
    // call paid a device `zeros` first: at 0.7 GB/s of CPU-written VRAM
    // (G6 round 7) that is a wasted memset of m*n*4 bytes on every shape that
    // the device refuses -- and the device refuses every decode shape, because
    // they have m % 64 != 0.
    if (device_preferred_int8_gemm(m, k, n)) {
      at::Tensor out = at::zeros({m, n}, self.options().dtype(at::kInt));
      const BoCtx* a = BoOf(self);
      const BoCtx* b = BoOf(mat2);
      const BoCtx* o = BoOf(out);
      if (a != nullptr && b != nullptr && o != nullptr) {
        // Element offsets for the same reason as _weight_int8pack_mm: a row- or
        // column-sliced int8 operand is contiguous and legal, and the packers
        // would otherwise read from the BO's base.
        const int8_t* a_base =
            static_cast<const int8_t*>(a->cpu) + self.storage_offset();
        const int8_t* b_base =
            static_cast<const int8_t*>(b->cpu) + mat2.storage_offset();
        int32_t* o_base = static_cast<int32_t*>(o->cpu) + out.storage_offset();
        const uint64_t a_va =
            a->va + static_cast<uint64_t>(self.storage_offset());
        const uint64_t b_va =
            b->va + static_cast<uint64_t>(mat2.storage_offset());
        const uint64_t o_va =
            o->va + static_cast<uint64_t>(out.storage_offset()) * 4u;
        // Fast path first: the provider's tile+ticket GEMM, which is what makes
        // int8 matmul worth running on this device.  The kernel reads its
        // operands from packed buffers, so the packers run here on the host.
        if (LaunchGemm32(m, n, k, a_base, b_base, o_base)) {
          return out;
        }
        // Naive one-element-per-item path (k = n = 64 only).
        if (k == kMmK && n == 64 && LoadMm() &&
            LaunchMm(m, n, a_va, b_va, o_va)) {
          return out;
        }
      }
    }
  }
  // The reference implementation, not a re-derivation of it.  This used to be
  // `at::matmul(self_cpu.to(kInt), mat2_cpu.to(kInt))`, which converted both
  // operands to int32 (4x the bytes) and then ran a generic integer matmul:
  // measured 4.5-6.8x slower than the CPU kernel that DEFINES this op, at
  // exactly the shapes that fall back here (STATUS G7 round 1: 1x1024x1024
  // 1.687 ms vs 0.368, 48x1024x48 2.908 vs 0.430).  Calling the reference also
  // removes any doubt about accumulation width and overflow semantics.
  // Both operands are contiguous (see `ok`), so the CPU view aliases the BO.
  const at::Tensor self_cpu = cpu_alias(self);
  const at::Tensor mat2_cpu = cpu_alias(mat2);
  return at::_int_mm(self_cpu, mat2_cpu).to(self.device());
}

// ---------------------------------------------------------------- gemm32
// (tile+ticket) The fast int8 GEMM family: `gemm32_1024.lgb`, ported from the
// provider's working path (kcd/lggpu_geom.h and kcd_i8.cc).  The naive mm_i8
// kernel runs at ~100 ns/MAC; this family is what the provider gets 104-108
// GFLOPS from.
//
// Contract:
//   * m % 64 == 0, n % 64 == 0, k % 16 == 0, blocks = (m/64)*(n/64) <= 2048
//   * geometry: waves (16, halved until it divides blocks) -> groups =
//     blocks/waves, items = blocks*32, grid = 32*waves, wg = 32
//   * A packed k-major by 32-row tiles of 16-k blocks; B packed by 32-column
//     tiles of 16-k blocks (32 lanes x 4 words)
//   * arg4 is a ticket buffer that must be ZEROED before every dispatch
//   * arg5..7 = gmagic, gshift, rows_real (division-free block-row decode);
//     this mapping is the one assumption to verify with the first small shape

bool gemm32_geom(int64_t m, int64_t k, int64_t n, Gemm32Geom* g) {
  if (m <= 0 || n <= 0 || k <= 0)
    return false;
  if (m % 64 || n % 64 || k % 16)
    return false;
  const uint32_t rows_real = static_cast<uint32_t>(m / 64);
  const uint32_t cols = static_cast<uint32_t>(n / 64);
  uint32_t gshift = 16;
  while ((1ull << gshift) <
         static_cast<unsigned long long>(rows_real) * 65536ull)
    ++gshift;
  const uint32_t gmagic =
      static_cast<uint32_t>(((1ull << gshift) + rows_real - 1) / rows_real);
  const uint64_t blocks = static_cast<uint64_t>(rows_real) * cols;
  if (blocks == 0 || blocks > 2048 || blocks > 0xffffu)
    return false;
  uint32_t waves = 16;
  while (waves > 1 && (blocks % waves) != 0)
    waves /= 2;
  g->rows_real = rows_real;
  g->cols = cols;
  g->blocks = static_cast<uint32_t>(blocks);
  g->gmagic = gmagic;
  g->gshift = gshift;
  g->groups = static_cast<uint32_t>(blocks / waves);
  g->items = static_cast<uint32_t>(blocks * 32);
  g->grid = 32 * waves;
  g->waves = waves;
  return true;
}

void pack_a(
    const int8_t* a,
    int k_src,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tr_end) {
  for (int tr = 0; tr < tr_end; ++tr) {
    for (int kb = 0; kb < kb_count; ++kb) {
      int32_t* out = packed + (static_cast<size_t>(tr) * kb_stride + kb) * 128;
      const int col = kb * 16;
      for (int g = 0; g < 8; ++g) {
        const int row0 = tr * 32 + 4 * g;
        int32_t group[16];
        for (int j = 0; j < 4; ++j) {
          const int8_t* src = a + static_cast<size_t>(row0 + j) * k_src + col;
          uint64_t p0 = 0, p1 = 0;
          std::memcpy(&p0, src, 8);
          std::memcpy(&p1, src + 8, 8);
          group[0 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p0));
          group[1 * 4 + j] =
              static_cast<int32_t>(static_cast<uint32_t>(p0 >> 32));
          group[2 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p1));
          group[3 * 4 + j] =
              static_cast<int32_t>(static_cast<uint32_t>(p1 >> 32));
        }
        std::memcpy(out + 16 * g, group, sizeof group);
      }
    }
  }
}

void pack_b(
    const int8_t* b,
    int n,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tc_end) {
  for (int tc = 0; tc < tc_end; ++tc) {
    for (int kb = 0; kb < kb_count; ++kb) {
      int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
      for (int lane = 0; lane < 32; ++lane) {
        const int row = kb * 16 + 4 * (lane % 4);
        const int col = tc * 32 + 4 * (lane / 4);
        uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        std::memcpy(&r0, b + static_cast<size_t>(row) * n + col, 4);
        std::memcpy(&r1, b + static_cast<size_t>(row + 1) * n + col, 4);
        std::memcpy(&r2, b + static_cast<size_t>(row + 2) * n + col, 4);
        std::memcpy(&r3, b + static_cast<size_t>(row + 3) * n + col, 4);
        out[lane * 4 + 0] = static_cast<int32_t>(
            (r0 & 0xffu) | ((r1 & 0xffu) << 8) | ((r2 & 0xffu) << 16) |
            ((r3 & 0xffu) << 24));
        out[lane * 4 + 1] = static_cast<int32_t>(
            ((r0 >> 8) & 0xffu) | (((r1 >> 8) & 0xffu) << 8) |
            (((r2 >> 8) & 0xffu) << 16) | (((r3 >> 8) & 0xffu) << 24));
        out[lane * 4 + 2] = static_cast<int32_t>(
            ((r0 >> 16) & 0xffu) | (((r1 >> 16) & 0xffu) << 8) |
            (((r2 >> 16) & 0xffu) << 16) | (((r3 >> 16) & 0xffu) << 24));
        out[lane * 4 + 3] = static_cast<int32_t>(
            ((r0 >> 24) & 0xffu) | (((r1 >> 24) & 0xffu) << 8) |
            (((r2 >> 24) & 0xffu) << 16) | (((r3 >> 24) & 0xffu) << 24));
      }
    }
  }
}

// BOs are kept across calls: allocating a KCD BO between dispatches costs
// ~100 ms (measured), so the arena only grows.

Gemm32Arena g_g32;

bool Ensure(Gemm32Arena& g, BoCtx** bo, size_t* have, size_t want) {
  (void)g;
  if (*bo != nullptr && *have >= want)
    return true;
  if (*bo != nullptr)
    g_pool.free_ctx(*bo);
  *bo = g_pool.alloc(want);
  if (*bo == nullptr)
    return false;
  *have = want;
  return true;
}

bool LaunchGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a,
    const int8_t* b,
    int32_t* c) {
  Gemm32Geom geom{};
  if (!gemm32_geom(m, k, n, &geom))
    return false;
  if (!LoadMmFrom(lggpu_kernel_path("gemm32_1024.lgb").c_str(), g_g32.image))
    return false;

  const int kb_count = static_cast<int>(k / 16);
  // The deployed image is `gemm32_1024.lgb`, and the provider's PickTierKb()
  // returns 112 for EVERY k: the image is built for a 112-block (1792-wide) K
  // stride and the caller chunks K into <=1792 around it, zeroing the unused
  // tail of each tile (ZeroPackedTail).  Using kb_count as the stride -- which
  // is what this code did first -- packs the operands at the wrong offsets, and
  // the kernel then reads unrelated bytes: measured 64x16x64 retired with
  // maxabs 80178 against the CPU reference.
  const int kb_stride = 112;
  if (kb_count > kb_stride)
    return false;
  const size_t a_bytes = static_cast<size_t>(m / 32) * kb_stride * 128 * 4;
  const size_t b_bytes = static_cast<size_t>(n / 32) * kb_stride * 128 * 4;
  const size_t c_bytes = static_cast<size_t>(m) * n * 4;
  const size_t t_bytes = 64u << 10;
  if (!Ensure(g_g32, &g_g32.a[0], &g_g32.a_bytes[0], a_bytes))
    return false;
  if (!Ensure(g_g32, &g_g32.b[0], &g_g32.b_bytes[0], b_bytes))
    return false;
  if (!Ensure(g_g32, &g_g32.c[0], &g_g32.c_bytes[0], c_bytes))
    return false;
  if (!Ensure(g_g32, &g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes))
    return false;

  const bool gprof = Cfg().prof;
  const auto gt0 = std::chrono::steady_clock::now();
  std::memset(g_g32.a[0]->cpu, 0, a_bytes);
  std::memset(g_g32.b[0]->cpu, 0, b_bytes);
  std::memset(g_g32.c[0]->cpu, 0, c_bytes);
  std::memset(
      g_g32.tickets[0]->cpu,
      0,
      t_bytes); // stale tickets => kernel does nothing
  const auto gt1 = std::chrono::steady_clock::now();
  pack_a(
      a,
      static_cast<int>(k),
      kb_stride,
      kb_count,
      static_cast<int32_t*>(g_g32.a[0]->cpu),
      static_cast<int>(m / 32));
  pack_b(
      b,
      static_cast<int>(n),
      kb_stride,
      kb_count,
      static_cast<int32_t*>(g_g32.b[0]->cpu),
      static_cast<int>(n / 32));
  const auto gt2 = std::chrono::steady_clock::now();
  if (gprof) {
    auto us = [](auto d) {
      return std::chrono::duration<double, std::micro>(d).count();
    };
    fprintf(
        stderr,
        "lggpu: PROF gemm32 clear=%.1fus pack=%.1fus (a=%zu B b=%zu B)\n",
        us(gt1 - gt0),
        us(gt2 - gt1),
        a_bytes,
        b_bytes);
  }

  const MmImage& img = g_g32.image;
  std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
  const uint64_t ptrs[8] = {
      g_g32.a[0]->va,
      g_g32.b[0]->va,
      g_g32.c[0]->va,
      static_cast<uint64_t>(n),
      g_g32.tickets[0]->va,
      static_cast<uint64_t>(geom.gmagic),
      static_cast<uint64_t>(geom.gshift),
      static_cast<uint64_t>(geom.rows_real)};
  const uint32_t* hdr = img.header.data();
  for (uint32_t i = 0; i < img.arg_count && i < 8; ++i) {
    const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                   off = hdr[14 + 4 * i + 2];
    if (off + size > kernarg.size())
      return false;
    if (kind == 1) {
      std::memcpy(kernarg.data() + off, &ptrs[i], 8);
    } else {
      const uint32_t v = static_cast<uint32_t>(ptrs[i]);
      std::memcpy(kernarg.data() + off, &v, size);
    }
  }
  const uint32_t rec = img.kernarg_bytes - 100;
  WriteGemm32Record(kernarg.data(), rec, geom.items, geom.groups, 32);

  LaunchSpec spec;
  spec.drm_fd = g_pool.drm_fd;
  spec.prog_va =
      img.code_va + static_cast<uint64_t>(img.code_start_word) * 4ull;
  spec.sgpr = img.sgpr;
  spec.vgpr = img.vgpr;
  spec.lds =
      16384; // the provider's SPEC dump; the kernel touches shared memory
  // ...but it does not DEPEND on what the launcher leaves in that window: an
  // in-process A/B (work/gate0/lggpu/provider_sm_ab.py) flips
  // ORT_LGGPU_KCD_ZERO_SM around the same call on the same tensors and gets
  // bit-identical output at 256x1024x256, 512^3, 1024^3 and 1024x1792x1024, all
  // exact against the CPU reference -- so this image writes before it reads,
  // and the 128 KiB memset (~190 us per dispatch, G6 round 7) is pure loss here
  // too. LGGPU_TORCH_SM_ZERO=1 forces the old behaviour back on.
  if (!Cfg().sm_zero)
    spec.skip_sm_zero = 1;
  // Private (scratch) bytes per wave.  Nothing in this backend ever set it, so
  // every dispatch ran with private_size 0; a kernel that spills then has every
  // wave writing the same scratch slots (LGGPUInstrInfo.cpp: address =
  // SPILL_BASE + lane*8 + 4*frameindex, and the per-wave base comes from here).
  // The ABI 6 gemm32 build spills, and its wrong words sit exactly in rows 1..3
  // of each four-row tile, so this override measures whether the two facts are
  // the same fact.
  if (Cfg().has_priv)
    spec.priv = static_cast<uint32_t>(Cfg().priv);
  spec.kernarg = kernarg.data();
  spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
  // One wave per work-group (LGGPU_GEOM_LANES); LaunchSpec defaults wg to 32
  // lanes.
  spec.grid[0] = geom.grid;
  // The kernel does not read A and B out of its argument record: the driver
  // patches their 64-bit addresses into code dwords 2/4 (A) and 6/8 (B) before
  // each launch (lggpu_compute.c:363-370 -> lggpu_shader_patch_global).  The
  // provider notes this is "the piece that made every previous attempt execute
  // and write nothing", which is exactly the symptom our first run showed
  // (retired, non-trivial but wrong values).
  //
  // ABI 6 must not do this: the dynamic build reads A and B from its argument
  // record, and the first four instructions are the preloaded-base address
  // arithmetic (v_mov v1,0x88c / v_mov v4,s6 / v_add / v_mov v5,s7), so writing
  // address halves into dwords 2/4/6/8 overwrites an opcode's immediate and a
  // whole instruction instead of two immediates.  The "zero patch" property the
  // ABI 6 work exists for starts here, in the host.
  if (!Cfg().no_patch && g_g32.image.version < 6) {
    uint32_t* code = static_cast<uint32_t*>(g_g32.image.code_bo->cpu);
    const uint32_t a_lo = static_cast<uint32_t>(g_g32.a[0]->va);
    const uint32_t a_hi = static_cast<uint32_t>(g_g32.a[0]->va >> 32);
    const uint32_t b_lo = static_cast<uint32_t>(g_g32.b[0]->va);
    const uint32_t b_hi = static_cast<uint32_t>(g_g32.b[0]->va >> 32);
    code[2] = a_lo;
    code[4] = a_hi;
    code[6] = b_lo;
    code[8] = b_hi;
  }
  const int rc = lggpu_kcd_launch_run(&spec);
  if (rc != 0) {
    fprintf(
        stderr,
        "lggpu: gemm32 launch rc=%d (m=%lld n=%lld k=%lld blocks=%u grid=%u)\n",
        rc,
        (long long)m,
        (long long)n,
        (long long)k,
        geom.blocks,
        geom.grid);
    return false;
  }
  std::memcpy(c, g_g32.c[0]->cpu, c_bytes);
  return true;
}

} // namespace at::native::lggpu
