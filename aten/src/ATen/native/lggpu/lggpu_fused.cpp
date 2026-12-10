// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: fused.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include "lggpu_backend.h"

namespace at::native::lggpu {

std::string probe_kernel(const std::string& path, int64_t items, int64_t lds) {
  std::vector<uint8_t> raw;
  std::string source;
  if (!lggpu_read_kernel_image(path.c_str(), &raw, &source))
    return "cannot open " + path;
  std::string bytes(
      reinterpret_cast<const char*>(raw.data()),
      reinterpret_cast<const char*>(raw.data()) + raw.size());
  if (bytes.size() < 56 || bytes.size() > (1u << 20))
    return "bad size";
  const uint32_t* w = reinterpret_cast<const uint32_t*>(bytes.data());
  if (w[0] != 0x4c47434cu)
    return "bad magic";
  const uint32_t args = w[4], patches = w[5], ksz = w[6], insn = w[11];
  const uint32_t code_start = 14 + 4 * args + 2 * patches;
  if (code_start * 4 + insn > bytes.size())
    return "truncated";
  BoCtx* code = g_pool.alloc(insn);
  if (!code)
    return "no code BO (VM?)";
  std::memcpy(code->cpu, bytes.data() + code_start * 4, insn);
  BoCtx* a = g_pool.alloc(64 << 10);
  BoCtx* b = g_pool.alloc(64 << 10);
  BoCtx* c = g_pool.alloc(64 << 10);
  BoCtx* d = g_pool.alloc(64 << 10);
  // Every one of the five is a real BO; the probe used to hand them to the
  // pool's free list zero times and leak them per call.
  auto release = [&]() {
    for (BoCtx* p : {code, a, b, c, d})
      if (p != nullptr)
        g_pool.free_ctx(p);
  };
  if (!a || !b || !c || !d) {
    release();
    return "no data BO (VM?)";
  }

  std::vector<uint8_t> kernarg(ksz + 16, 0);
  uint64_t ptrs[4] = {a->va, b->va, c->va, d->va};
  uint32_t next_ptr = 0;
  for (uint32_t i = 0; i < args; ++i) {
    const uint32_t kind = w[14 + 4 * i + 0], size = w[14 + 4 * i + 1],
                   off = w[14 + 4 * i + 2];
    if (off + size > kernarg.size()) {
      release();
      return "arg record past kernarg";
    }
    if (kind == 1) {
      const uint64_t v = ptrs[next_ptr % 4];
      ++next_ptr;
      std::memcpy(kernarg.data() + off, &v, 8);
    } else {
      const uint32_t v = static_cast<uint32_t>(items);
      std::memcpy(kernarg.data() + off, &v, size);
    }
  }
  // ksz - 100 underflowed for a short argument record and wrote the geometry
  // block past the end of the vector.
  if (w[1] >= 5 && ksz >= 100) {
    const uint32_t rec = ksz - 100;
    const uint32_t groups = static_cast<uint32_t>(items) / 32u;
    WriteGemm32Record(
        kernarg.data(), rec, static_cast<uint64_t>(items), groups, 32);
  }
  LaunchSpec spec;
  spec.drm_fd = g_pool.drm_fd;
  spec.prog_va = code->va;
  spec.sgpr = w[8];
  spec.vgpr = w[7];
  spec.lds = static_cast<uint32_t>(lds);
  spec.kernarg = kernarg.data();
  spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
  spec.grid[0] = static_cast<uint32_t>(items);
  const int rc = lggpu_kcd_launch_run(&spec);
  const unsigned long long code_va = static_cast<unsigned long long>(code->va);
  release();
  char buf[256];
  std::snprintf(
      buf,
      sizeof buf,
      "rc=%d kernarg=%u args=%u ver=%u code_va=0x%llx",
      rc,
      ksz,
      args,
      w[1],
      code_va);
  return std::string(buf);
}

} // namespace at::native::lggpu
namespace at::native::lggpu {
// lggpu.pack_in_place_(w): the CALLER gives up the weight's original
// layout so the backend can keep the packed one inside the weight's own BO.
// Opt-in by construction: nothing here runs unless a caller asks for it
// explicitly, so the default path (which keeps user tensors read-only) is
// untouched.
//
// Why it matters: without it every weight exists twice on the device (the
// tensor plus the pack cache's copy), 1472 + 1472 MiB for a 1.5B model, which
// puts the process against the ~2.9 GiB wall where the largest pack starts
// failing with rc=-12 and the weights path loses 1.6x (G7-perf.md 44-47).
void pack_in_place_tensor(
    const ::at::Tensor& w,
    const std::optional<::at::Tensor>& scales) {
  TORCH_CHECK(
      w.is_lggpu(), "pack_in_place_: the weight must be on the lggpu device");
  // Two dialects, selected by the weight's dtype:
  //   int8 [n][k]     -> the v7/v12u int8 GEMV layout (packed by PackGemv7*)
  //   uint8 [n][k/2]  -> the v13 int4 GEMV layout (packed by PackGemv13Q4),
  //                      which also needs `scales` [n][k/128] fp32 on the
  //                      device
  LggpuSyncBeforeHostRead();
  if (w.scalar_type() == ::at::kByte) {
    TORCH_CHECK(
        scales.has_value() && scales->is_lggpu() &&
            scales->scalar_type() == ::at::kFloat && scales->dim() == 2 &&
            scales->is_contiguous(),
        "pack_in_place_: int4 weights need contiguous fp32 scales [n][k/128] on "
        "the device");
    TORCH_CHECK(
        w.dim() == 2 && w.is_contiguous(),
        "pack_in_place_: a 2-D contiguous weight is required");
    const int64_t n = w.size(0), k = w.size(1) * 2;
    TORCH_CHECK(
        n > 0 && k > 0 && k <= 18944 && (k % 128) == 0,
        "pack_in_place_: int4 k must be a positive multiple of 128 <= 18944, got ",
        k);
    TORCH_CHECK(
        scales->size(0) == n && scales->size(1) == k / 128,
        "pack_in_place_: scales must be [n][k/128]");
    TORCH_CHECK(
        !Cfg().gemv_npad,
        "pack_in_place_: LGGPU_TORCH_GEMV_NPAD must be off (in-place needs np == n)");
    int64_t k_tier = 0, n_pad = 0;
    TORCH_CHECK(
        Gemv13SlotGeometry(n, k, &k_tier, &n_pad) && k_tier == k && n_pad == n,
        "pack_in_place_: int4 weights require exact tier and padding (got n=",
        n,
        " k=",
        k,
        ", slot k_tier=",
        k_tier,
        " n_pad=",
        n_pad,
        ")");
    TORCH_CHECK(
        w.storage_offset() == 0 && scales->storage_offset() == 0,
        "pack_in_place_: views are not supported");
    if (g_inplace_q4.count(w.data_ptr()) != 0)
      return; // already converted
    const BoCtx* wb = BoOf(w);
    TORCH_CHECK(wb != nullptr, "pack_in_place_: no BO context for the weight");
    const size_t w_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) / 2u;
    const size_t s_bytes =
        static_cast<size_t>(k / 128) * static_cast<size_t>(n) * 4u;
    TORCH_CHECK(
        wb->size >= w_bytes,
        "pack_in_place_: the weight's BO cannot hold the packed layout");
    std::vector<uint8_t> tmp(w_bytes);
    BoCtx* s_bo = g_pool.alloc(s_bytes);
    if (s_bo == nullptr) {
      TORCH_CHECK(
          false, "pack_in_place_: no BO of ", s_bytes, " bytes for scales");
    }
    PackGemv13Q4(
        w.data_ptr<uint8_t>(),
        scales->data_ptr<float>(),
        n,
        n,
        k,
        k,
        tmp.data(),
        static_cast<float*>(s_bo->cpu));
    // Prefer BIOS VRAM for in-place packed weights: saves ~1.9 GiB of GTT/RAM
    // and streams at higher VRAM bandwidth (~14-16 GB/s vs ~11 GB/s).  Swapping
    // storage's DataPtr triggers bo_deleter on the old GTT BO immediately.
    BoCtx* target_w = nullptr;
    if (!wb->vram_suballoc) {
      if (BoCtx* v_bo = g_vram_pool.alloc(w_bytes)) {
        // The tensor owns this BO from here on, so it must be accounted like
        // any other client allocation: bo_deleter calls on_free, and without a
        // matching on_alloc the tracked stat goes negative and trips the
        // internal assert in c10::CachingAllocator::Stat::decrease at teardown.
        g_alloc_stats.on_alloc(static_cast<size_t>(v_bo->size), true);
        std::memcpy(v_bo->cpu, tmp.data(), w_bytes);
        __sync_synchronize();
        const_cast<::at::Tensor&>(w).storage().set_data_ptr_noswap(c10::DataPtr(
            v_bo->cpu, v_bo, &LggpuAllocator::bo_deleter, w.device()));
        target_w = v_bo;
      }
    }
    if (target_w == nullptr) {
      std::memcpy(wb->cpu, tmp.data(), w_bytes);
      target_w = const_cast<BoCtx*>(wb);
    }
    InplaceQ4 e;
    e.w = target_w;
    e.s = s_bo;
    g_inplace_q4[w.data_ptr()] = e;
    return;
  }
  TORCH_CHECK(
      w.scalar_type() == ::at::kChar,
      "pack_in_place_: the weight must be int8 or packed-int4 uint8");
  TORCH_CHECK(
      w.dim() == 2 && w.is_contiguous(),
      "pack_in_place_: a 2-D contiguous weight is required");
  const int64_t n = w.size(0), k = w.size(1);
  TORCH_CHECK(
      n > 0 && k > 0 && (k % 32) == 0,
      "pack_in_place_: k must be a positive multiple of 32, got ",
      k);
  TORCH_CHECK(
      !Cfg().gemv_npad,
      "pack_in_place_: LGGPU_TORCH_GEMV_NPAD must be off (in-place needs np == n)");
  int64_t k_tier = 0, n_pad = 0;
  TORCH_CHECK(
      Gemv7SlotGeometry(n, k, Cfg().gemv_u4, &k_tier, &n_pad) && k_tier == k &&
          n_pad == n,
      "pack_in_place_: int8 weights require exact tier and padding (got n=",
      n,
      " k=",
      k,
      ", slot k_tier=",
      k_tier,
      " n_pad=",
      n_pad,
      ")");
  TORCH_CHECK(
      w.storage_offset() >= 0, "pack_in_place_: negative storage_offset");
  const uint64_t byte_off = static_cast<uint64_t>(w.storage_offset());
  if (g_inplace.count(w.data_ptr()) != 0)
    return; // already converted
  const BoCtx* bo = BoOf(w);
  TORCH_CHECK(bo != nullptr, "pack_in_place_: no BO context for this weight");
  const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(k);
  TORCH_CHECK(
      bo->size >= byte_off + bytes,
      "pack_in_place_: the weight's BO (",
      bo->size,
      " bytes) cannot hold the packed layout (",
      byte_off + bytes,
      " bytes)");
  std::vector<uint8_t> stage(bytes);
  if (Cfg().gemv_u4) {
    PackGemv7U4(w.data_ptr<int8_t>(), n, n, k, k, stage.data());
  } else {
    PackGemv7(w.data_ptr<int8_t>(), n, n, k, k, stage.data());
  }
  BoCtx* target_w = nullptr;
  if (byte_off == 0 && !bo->vram_suballoc) {
    if (BoCtx* v_bo = g_vram_pool.alloc(bytes)) {
      // Same accounting as the int4 arm above: the swapped-in BO becomes a
      // client allocation, so it needs the on_alloc that bo_deleter expects.
      g_alloc_stats.on_alloc(static_cast<size_t>(v_bo->size), true);
      std::memcpy(v_bo->cpu, stage.data(), bytes);
      __sync_synchronize();
      const_cast<::at::Tensor&>(w).storage().set_data_ptr_noswap(c10::DataPtr(
          v_bo->cpu, v_bo, &LggpuAllocator::bo_deleter, w.device()));
      target_w = v_bo;
    }
  }
  if (target_w != nullptr) {
    BoCtx entry{};
    entry.va = target_w->va;
    entry.size = target_w->size;
    entry.cpu = target_w->cpu;
    entry.vram_suballoc = true;
    g_inplace[w.data_ptr()] = entry;
  } else {
    uint8_t* dst_cpu = static_cast<uint8_t*>(bo->cpu) + byte_off;
    std::memcpy(dst_cpu, stage.data(), bytes);
    BoCtx entry{};
    entry.va = bo->va + byte_off;
    entry.size = bo->size - byte_off;
    entry.cpu = dst_cpu;
    g_inplace[w.data_ptr()] = entry;
  }
}

// ------------------------------------------------ G9: fused UMA host ops
// Target for torch.compile(backend="lggpu") FX pattern fusion.  Each op runs
// directly on the UMA host pointers (GTT BO mappings or CPU tensors) in one
// pass, replacing 3..14 cpu_fallback round-trips per call (~34 ms/token in
// Qwen2.5-1.5B decode: rmsnorm 13.2 + rope 13.4 + silu*up 7.6 ms).  Zero GPU
// dispatches and zero new kernel images.
static ::at::Tensor alloc_same_device_shape(
    const ::at::Tensor& ref,
    ::at::IntArrayRef sizes) {
  if (ref.is_lggpu()) {
    return empty_memory_format(
        sizes,
        ref.scalar_type(),
        ::c10::Layout::Strided,
        ref.device(),
        false,
        std::nullopt);
  }
  return ::at::empty(sizes, ref.options());
}

static ::at::Tensor alloc_same_device(const ::at::Tensor& ref) {
  return alloc_same_device_shape(ref, ref.sizes());
}

::at::Tensor rms_norm_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    double eps) {
  LggpuSyncBeforeHostRead();
  TORCH_CHECK(
      x_in.scalar_type() == ::at::kFloat && w_in.scalar_type() == ::at::kFloat,
      "lggpu.rms_norm: fp32 required");
  TORCH_CHECK(
      x_in.dim() >= 1 && w_in.dim() == 1 && x_in.size(-1) == w_in.size(0),
      "lggpu.rms_norm: w must be 1-D matching x.size(-1)");
  const ::at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  const ::at::Tensor w = w_in.is_contiguous() ? w_in : w_in.contiguous();
  ::at::Tensor out = alloc_same_device(x);
  const int64_t d = x.size(-1);
  TORCH_CHECK(d > 0, "lggpu.rms_norm: last dim must be > 0");
  const int64_t rows = x.numel() / d;
  at::native::lsx_rms_norm_f32(
      x.data_ptr<float>(),
      w.data_ptr<float>(),
      out.data_ptr<float>(),
      rows,
      d,
      eps);
  return out;
}

::at::Tensor layer_norm_fused(
    const ::at::Tensor& x_in,
    const std::optional<::at::Tensor>& w_in,
    const std::optional<::at::Tensor>& b_in,
    double eps) {
  LggpuSyncBeforeHostRead();
  TORCH_CHECK(
      x_in.scalar_type() == ::at::kFloat, "lggpu.layer_norm: fp32 required");
  TORCH_CHECK(x_in.dim() >= 1, "lggpu.layer_norm: x must be >= 1-D");
  const ::at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  const int64_t d = x.size(-1);
  TORCH_CHECK(d > 0, "lggpu.layer_norm: last dim must be > 0");
  const int64_t rows = x.numel() / d;
  ::at::Tensor w_c, b_c;
  const float* wp = nullptr;
  const float* bp = nullptr;
  if (w_in.has_value() && w_in->defined()) {
    TORCH_CHECK(
        w_in->scalar_type() == ::at::kFloat && w_in->numel() == d,
        "lggpu.layer_norm: weight shape/dtype mismatch");
    w_c = w_in->is_contiguous() ? *w_in : w_in->contiguous();
    wp = w_c.data_ptr<float>();
  }
  if (b_in.has_value() && b_in->defined()) {
    TORCH_CHECK(
        b_in->scalar_type() == ::at::kFloat && b_in->numel() == d,
        "lggpu.layer_norm: bias shape/dtype mismatch");
    b_c = b_in->is_contiguous() ? *b_in : b_in->contiguous();
    bp = b_c.data_ptr<float>();
  }
  ::at::Tensor out = alloc_same_device(x);
  at::native::lsx_layer_norm_f32(
      x.data_ptr<float>(), wp, bp, out.data_ptr<float>(), rows, d, eps);
  return out;
}

::at::Tensor gelu_fused(const ::at::Tensor& x_in, bool approximate_tanh) {
  LggpuSyncBeforeHostRead();
  TORCH_CHECK(x_in.scalar_type() == ::at::kFloat, "lggpu.gelu: fp32 required");
  const ::at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  ::at::Tensor out = alloc_same_device(x);
  at::native::lsx_gelu_f32(
      x.data_ptr<float>(),
      out.data_ptr<float>(),
      x.numel(),
      approximate_tanh ? 1 : 0);
  return out;
}

::at::Tensor swiglu_fused(
    const ::at::Tensor& gate_in,
    const ::at::Tensor& up_in) {
  LggpuSyncBeforeHostRead();
  TORCH_CHECK(
      gate_in.scalar_type() == ::at::kFloat &&
          up_in.scalar_type() == ::at::kFloat,
      "lggpu.swiglu: fp32 required");
  TORCH_CHECK(
      gate_in.sizes().equals(up_in.sizes()),
      "lggpu.swiglu: gate and up must have the same shape");
  // Fast zero-copy path for merged gate_up.split((I, I), dim=-1): gate and up
  // are contiguous halves of each 2*I row (stride(-1) == 1, stride(-2) == 2*I,
  // up == gate + I).
  if (!gate_in.is_contiguous() && gate_in.dim() >= 2 &&
      gate_in.stride(-1) == 1 && up_in.stride(-1) == 1) {
    const int64_t inter = gate_in.size(-1);
    const int64_t rows = gate_in.numel() / (inter > 0 ? inter : 1);
    bool split_ok =
        (inter > 0 &&
         up_in.data_ptr<float>() == gate_in.data_ptr<float>() + inter &&
         gate_in.stride(-2) == 2 * inter && up_in.stride(-2) == 2 * inter);
    int64_t exp_stride = 2 * inter * gate_in.size(-2);
    for (int64_t d = gate_in.dim() - 3; d >= 0 && split_ok; --d) {
      if (gate_in.size(d) > 1 &&
          (gate_in.stride(d) != exp_stride || up_in.stride(d) != exp_stride)) {
        split_ok = false;
      }
      exp_stride *= gate_in.size(d);
    }
    if (split_ok) {
      ::at::Tensor out = gate_in.is_lggpu()
          ? empty_memory_format(
                gate_in.sizes(),
                ::at::kFloat,
                ::c10::Layout::Strided,
                gate_in.device(),
                false,
                std::nullopt)
          : ::at::empty(gate_in.sizes(), gate_in.options());
      at::native::lsx_swiglu_split_f32(
          gate_in.data_ptr<float>(), out.data_ptr<float>(), rows, inter);
      return out;
    }
  }
  const ::at::Tensor gate =
      gate_in.is_contiguous() ? gate_in : gate_in.contiguous();
  const ::at::Tensor up = up_in.is_contiguous() ? up_in : up_in.contiguous();
  ::at::Tensor out = alloc_same_device(gate);
  at::native::lsx_swiglu_f32(
      gate.data_ptr<float>(),
      up.data_ptr<float>(),
      out.data_ptr<float>(),
      gate.numel());
  return out;
}

::at::Tensor rope_fused(
    const ::at::Tensor& q_in,
    const ::at::Tensor& cos_in,
    const ::at::Tensor& sin_in) {
  LggpuSyncBeforeHostRead();
  TORCH_CHECK(
      q_in.scalar_type() == ::at::kFloat &&
          cos_in.scalar_type() == ::at::kFloat &&
          sin_in.scalar_type() == ::at::kFloat,
      "lggpu.rope: fp32 required");
  TORCH_CHECK(
      q_in.dim() >= 1 && (q_in.size(-1) % 2) == 0,
      "lggpu.rope: last dim must be even");
  const ::at::Tensor q = q_in.is_contiguous() ? q_in : q_in.contiguous();
  const ::at::Tensor c = cos_in.is_contiguous() ? cos_in : cos_in.contiguous();
  const ::at::Tensor s = sin_in.is_contiguous() ? sin_in : sin_in.contiguous();
  const int64_t d = q.size(-1);
  TORCH_CHECK(d > 0, "lggpu.rope: last dim must be > 0");
  TORCH_CHECK(
      c.size(-1) == d && s.size(-1) == d,
      "lggpu.rope: cos/sin last dim must match q");
  ::at::Tensor out = alloc_same_device(q);
  const int64_t q_rows = q.numel() / d;
  const int64_t c_rows = c.numel() / d;
  const int64_t s_rows = s.numel() / d;
  const float* qp = q.data_ptr<float>();
  const float* cp = c.data_ptr<float>();
  const float* sp = s.data_ptr<float>();
  float* yp = out.data_ptr<float>();
  if (c_rows == 1 && s_rows == 1) {
#ifdef _OPENMP
#pragma omp parallel if (q_rows * d >= 16384)
    {
      const int tid = omp_get_thread_num();
      const int nth = omp_get_num_threads();
      const int64_t r0 = (q_rows * tid) / nth;
      const int64_t r1 = (q_rows * (tid + 1)) / nth;
      if (r1 > r0) {
        at::native::lsx_rope_f32(
            qp + r0 * d, cp, sp, yp + r0 * d, r1 - r0, 1, d);
      }
    }
#else
    at::native::lsx_rope_f32(qp, cp, sp, yp, q_rows, 1, d);
#endif
    return out;
  }
  const ::at::Tensor c_view = c.expand(q.sizes());
  const ::at::Tensor s_view = s.expand(q.sizes());
  if (q.dim() >= 3 && c_view.stride(-1) == 1 && s_view.stride(-1) == 1 &&
      c_view.stride(-2) == 0 && s_view.stride(-2) == 0) {
    // Common prefill [..., S, H, D] with [..., S, 1, D] cos/sin: share one
    // cos/sin row across all H heads per outer position in parallel, avoiding
    // materializing two expanded [B, S, H, D] buffers.
    const int64_t h_dim = q.size(-2);
    const int64_t outer_rows = q_rows / h_dim;
    const int nd_outer = static_cast<int>(q.dim() - 2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (outer_rows * h_dim * d >= 16384)
#endif
    for (int64_t o = 0; o < outer_rows; ++o) {
      int64_t tmp = o;
      int64_t coff = 0;
      int64_t soff = 0;
      for (int ax = nd_outer - 1; ax >= 0; --ax) {
        const int64_t dim_sz = q.size(ax);
        const int64_t coord = tmp % dim_sz;
        tmp /= dim_sz;
        coff += coord * c_view.stride(ax);
        soff += coord * s_view.stride(ax);
      }
      at::native::lsx_rope_f32(
          qp + o * h_dim * d,
          cp + coff,
          sp + soff,
          yp + o * h_dim * d,
          h_dim,
          1,
          d);
    }
    return out;
  }
  const ::at::Tensor c_exp = (c.sizes() == q.sizes()) ? c : c_view.contiguous();
  const ::at::Tensor s_exp = (s.sizes() == q.sizes()) ? s : s_view.contiguous();
  const float* cep = c_exp.data_ptr<float>();
  const float* sep = s_exp.data_ptr<float>();
#ifdef _OPENMP
#pragma omp parallel if (q_rows * d >= 16384)
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const int64_t r0 = (q_rows * tid) / nth;
    const int64_t r1 = (q_rows * (tid + 1)) / nth;
    if (r1 > r0) {
      at::native::lsx_rope_f32(
          qp + r0 * d,
          cep + r0 * d,
          sep + r0 * d,
          yp + r0 * d,
          r1 - r0,
          r1 - r0,
          d);
    }
  }
#else
  at::native::lsx_rope_f32(qp, cep, sep, yp, q_rows, q_rows, d);
#endif
  return out;
}

::at::Tensor gqa_attention_fused(
    const ::at::Tensor& q_in,
    const ::at::Tensor& k_in,
    const ::at::Tensor& v_in,
    std::optional<double> scale,
    const std::optional<::at::Tensor>& attn_mask,
    const std::optional<::at::Tensor>& bool_mask,
    bool is_causal) {
  const bool kv_is_f16 =
      (k_in.scalar_type() == ::at::kHalf && v_in.scalar_type() == ::at::kHalf);
  TORCH_CHECK(
      q_in.scalar_type() == ::at::kFloat &&
          ((k_in.scalar_type() == ::at::kFloat &&
            v_in.scalar_type() == ::at::kFloat) ||
           kv_is_f16),
      "lggpu.gqa_attention: fp32 q and fp32/fp16 k/v required");
  TORCH_CHECK(
      q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4,
      "lggpu.gqa_attention: 4-D [B, H, S/T, D] tensors required");
  const int64_t B = q_in.size(0), Hq = q_in.size(1), S = q_in.size(2),
                D = q_in.size(3);
  const int64_t Hkv = k_in.size(1), T = k_in.size(2);
  TORCH_CHECK(
      k_in.size(0) == B && k_in.size(3) == D && v_in.size(0) == B &&
          v_in.size(1) == Hkv && v_in.size(2) == T && v_in.size(3) == D,
      "lggpu.gqa_attention: mismatched q/k/v shapes");
  TORCH_CHECK(
      Hkv > 0 && (Hq % Hkv) == 0,
      "lggpu.gqa_attention: Hq must be a multiple of Hkv");
  /* The fused causal arm implements S == T only.  With S != T aten's reference
   * is the TOP-LEFT mask (row i attends j <= i, verified against the math
   * backend on the board: 4.9e-08), while the kernel's causal flag produced a
   * different mask for S < T and applied none at all for S > T (rel ~1.0 both
   * ways).  Materialise the same mask and take the masked path. */
  if (is_causal && S != T) {
    const ::at::Tensor keep = ::at::tril(::at::ones({S, T}, q_in.options()));
    const ::at::Tensor causal =
        ::at::zeros({S, T}, q_in.options()).masked_fill_(keep == 0, -1e30f);
    return gqa_attention_fused(
        q_in, k_in, v_in, scale, causal, std::nullopt, false);
  }
  /* An explicit scale=0.0 used to be read as "not given" and replaced by
   * 1/sqrt(D); the optional distinguishes them the way aten does. */
  const float sc = scale.has_value()
      ? static_cast<float>(*scale)
      : static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
  if (S == 0 || T == 0 || B == 0 || Hq == 0) {
    /* No key to attend to.  The kernel returns early and would leave the output
     * untouched; the reference path produces zeros (an empty matmul). */
    return ::at::zeros(q_in.sizes(), q_in.options());
  }
  auto check_mask_noop = [](const std::optional<::at::Tensor>& m) -> bool {
    if (!m.has_value() || !m->defined())
      return true;
    if (m->scalar_type() == ::at::kFloat) {
      const ::at::Tensor mc = m->is_contiguous() ? *m : m->contiguous();
      const float* mp = mc.data_ptr<float>();
      const int64_t n = mc.numel();
      for (int64_t i = 0; i < n; ++i) {
        if (mp[i] != 0.0f)
          return false;
      }
      return true;
    }
    if (m->scalar_type() == ::at::kBool) {
      const ::at::Tensor mc = m->is_contiguous() ? *m : m->contiguous();
      const bool* mp = mc.data_ptr<bool>();
      const int64_t n = mc.numel();
      for (int64_t i = 0; i < n; ++i) {
        if (!mp[i])
          return false;
      }
      return true;
    }
    return false;
  };
  const bool mask_is_noop =
      check_mask_noop(attn_mask) && check_mask_noop(bool_mask);
  int64_t T_valid = T;
  bool mask_is_causal = is_causal && mask_is_noop && S > 1 && T >= S;
  bool mask_matched_prefix = false;
  if (!mask_is_noop && !is_causal && S >= 1 && T >= S) {
    // Recognise both full causal masks (DynamicCache, T_valid == T) and
    // prefix-valid StaticCache masks (decode S==1: [0..lim0] valid,
    // [lim0+1..T-1] masked; prefill S>1: row s has [0..lim0+s] valid,
    // [lim0+s+1..T-1] masked) with zero copy via T_stride = T.
    auto match_prefix_causal = [&](const std::optional<::at::Tensor>& m,
                                   int64_t* out_t_valid) -> bool {
      if (!m.has_value() || !m->defined())
        return false;
      if (m->dim() != 4 || m->size(2) != S || m->size(3) != T)
        return false;
      if (m->size(0) != 1 && m->size(0) != B)
        return false;
      if (m->size(1) != 1 && m->size(1) != Hq)
        return false;
      const ::at::Tensor mc = m->is_contiguous() ? *m : m->contiguous();
      const int64_t planes = mc.size(0) * mc.size(1);
      if (mc.scalar_type() == ::at::kFloat) {
        const float* mp = mc.data_ptr<float>();
        int64_t lim0 = -1;
        for (int64_t t = 0; t < T; ++t) {
          if (mp[t] == 0.0f)
            lim0 = t;
          else
            break;
        }
        if (lim0 < 0 || lim0 + S > T)
          return false;
        for (int64_t p = 0; p < planes; ++p) {
          const float* pm = mp + p * S * T;
          for (int64_t s = 0; s < S; ++s) {
            const int64_t lim = lim0 + s;
            const float* row = pm + s * T;
            for (int64_t t = 0; t <= lim; ++t) {
              if (row[t] != 0.0f)
                return false;
            }
            for (int64_t t = lim + 1; t < T; ++t) {
              if (!(row[t] <= -1e4f))
                return false;
            }
          }
        }
        *out_t_valid = lim0 + S;
        return true;
      }
      if (mc.scalar_type() == ::at::kBool) {
        const bool* mp = mc.data_ptr<bool>();
        int64_t lim0 = -1;
        for (int64_t t = 0; t < T; ++t) {
          if (mp[t])
            lim0 = t;
          else
            break;
        }
        if (lim0 < 0 || lim0 + S > T)
          return false;
        for (int64_t p = 0; p < planes; ++p) {
          const bool* pm = mp + p * S * T;
          for (int64_t s = 0; s < S; ++s) {
            const int64_t lim = lim0 + s;
            const bool* row = pm + s * T;
            for (int64_t t = 0; t <= lim; ++t) {
              if (!row[t])
                return false;
            }
            for (int64_t t = lim + 1; t < T; ++t) {
              if (row[t])
                return false;
            }
          }
        }
        *out_t_valid = lim0 + S;
        return true;
      }
      return false;
    };
    const bool a_noop = check_mask_noop(attn_mask);
    const bool b_noop = check_mask_noop(bool_mask);
    int64_t tv = T;
    if ((a_noop && match_prefix_causal(bool_mask, &tv)) ||
        (b_noop && match_prefix_causal(attn_mask, &tv))) {
      T_valid = tv;
      mask_matched_prefix = true;
      mask_is_causal = (S > 1);
    }
  }
  if (!mask_is_noop && !mask_matched_prefix && !mask_is_causal) {
    // Fast per-batch contiguous-window decode path (S == 1): handles batched
    // left-padding (e.g. batch=4 decode) and sliding-window decode masks [B, 1,
    // 1, T] directly on 8-core LSX FlashDecoding without copying Q/K/V to CPU.
    if (S == 1 && !is_causal) {
      const std::optional<::at::Tensor>& m_use =
          (attn_mask.has_value() && attn_mask->defined() &&
           check_mask_noop(bool_mask))
          ? attn_mask
          : ((bool_mask.has_value() && bool_mask->defined() &&
              check_mask_noop(attn_mask))
                 ? bool_mask
                 : attn_mask);
      if (m_use.has_value() && m_use->defined() && m_use->dim() == 4 &&
          (m_use->size(0) == B || m_use->size(0) == 1) && m_use->size(1) == 1 &&
          m_use->size(2) == 1 && m_use->size(3) == T &&
          (m_use->scalar_type() == ::at::kFloat ||
           m_use->scalar_type() == ::at::kBool)) {
        const ::at::Tensor mc =
            m_use->is_contiguous() ? *m_use : m_use->contiguous();
        std::vector<int64_t> t0_b(static_cast<size_t>(B), 0);
        std::vector<int64_t> t1_b(static_cast<size_t>(B), 0);
        bool all_windows = true;
        for (int64_t b = 0; b < B && all_windows; ++b) {
          const int64_t mb = (mc.size(0) == 1) ? 0 : b;
          int64_t first = -1, last = -1;
          if (mc.scalar_type() == ::at::kFloat) {
            const float* row = mc.data_ptr<float>() + mb * T;
            for (int64_t t = 0; t < T; ++t) {
              if (row[t] == 0.0f) {
                if (first < 0)
                  first = t;
                if (last >= 0 && t != last + 1) {
                  all_windows = false;
                  break;
                }
                last = t;
              } else if (!(row[t] <= -1e4f)) {
                all_windows = false;
                break;
              }
            }
          } else {
            const bool* row = mc.data_ptr<bool>() + mb * T;
            for (int64_t t = 0; t < T; ++t) {
              if (row[t]) {
                if (first < 0)
                  first = t;
                if (last >= 0 && t != last + 1) {
                  all_windows = false;
                  break;
                }
                last = t;
              }
            }
          }
          if (first < 0) {
            all_windows = false;
          } else {
            t0_b[static_cast<size_t>(b)] = first;
            t1_b[static_cast<size_t>(b)] = last + 1;
          }
        }
        if (all_windows) {
          const ::at::Tensor q =
              q_in.is_contiguous() ? q_in : q_in.contiguous();
          const ::at::Tensor k =
              k_in.is_contiguous() ? k_in : k_in.contiguous();
          const ::at::Tensor v =
              v_in.is_contiguous() ? v_in : v_in.contiguous();
          ::at::Tensor out = alloc_same_device(q);
          for (int64_t b = 0; b < B; ++b) {
            const int64_t t0 = t0_b[static_cast<size_t>(b)];
            const int64_t tlen = t1_b[static_cast<size_t>(b)] - t0;
            const float* qb = q.data_ptr<float>() + b * Hq * D;
            float* ob = out.data_ptr<float>() + b * Hq * D;
            if (kv_is_f16) {
              const uint16_t* kb =
                  reinterpret_cast<const uint16_t*>(k.data_ptr()) +
                  (b * Hkv * T + t0) * D;
              const uint16_t* vb =
                  reinterpret_cast<const uint16_t*>(v.data_ptr()) +
                  (b * Hkv * T + t0) * D;
              at::native::lsx_gqa_attention_f16kv_f32(
                  qb, kb, vb, ob, 1, Hq, Hkv, 1, tlen, T, D, sc, 0);
            } else {
              const float* kb = k.data_ptr<float>() + (b * Hkv * T + t0) * D;
              const float* vb = v.data_ptr<float>() + (b * Hkv * T + t0) * D;
              at::native::lsx_gqa_attention_f32(
                  qb, kb, vb, ob, 1, Hq, Hkv, 1, tlen, T, D, sc, 0);
            }
          }
          return out;
        }
      }
    }
    // General masked path (e.g. arbitrary 2D padding mask or prefill
    // sliding-window).
    const bool trace = g_fb_prof.enabled();
    const auto t0 = trace ? std::chrono::steady_clock::now()
                          : std::chrono::steady_clock::time_point{};
    // Vision prefill: QK and PV are large enough to use the device fp32 tile
    // GEMM; the additive mask and softmax stay on the host because this board
    // has no softmax kernel and the host softmax is small next to the GEMMs.
    // Only take this path when both matmuls are guaranteed to land on the
    // device (whole 64 blocks, fp32, contiguous); otherwise fall through to
    // the existing host path.
    const bool dev_gemm_ok = !kv_is_f16 && (D % 64) == 0 &&
        q_in.scalar_type() == ::at::kFloat &&
        k_in.scalar_type() == ::at::kFloat &&
        v_in.scalar_type() == ::at::kFloat &&
        !(bool_mask.has_value() && bool_mask->defined()) &&
        attn_mask.has_value() && attn_mask->defined() &&
        attn_mask->scalar_type() == ::at::kFloat;
    if (dev_gemm_ok) {
      const ::at::Tensor q = q_in.is_contiguous() ? q_in : q_in.contiguous();
      const ::at::Tensor k = k_in.is_contiguous() ? k_in : k_in.contiguous();
      const ::at::Tensor v = v_in.is_contiguous() ? v_in : v_in.contiguous();
      const ::at::Tensor mask_cpu = attn_mask->to(::at::kCPU);
      const int64_t Sp = ((S + 63) / 64) * 64;
      const int64_t Tp = ((T + 63) / 64) * 64;
      // The fp32 tile GEMM needs whole 64 blocks in both output dimensions.
      // Vision windows are 14x14 = 196, so pad once here instead of letting
      // every attention call fall back to the host.
      auto zeros_dev = [&](std::initializer_list<int64_t> shape) {
        return ::at::zeros(shape, q.options().device(::at::kCPU))
            .to(q.device());
      };
      ::at::Tensor qp, kp, vp, mask_pad;
      if (Sp == S && Tp == T) {
        qp = q;
        kp = k;
        vp = v;
        mask_pad = mask_cpu;
      } else {
        qp = zeros_dev({B, Hq, Sp, D});
        kp = zeros_dev({B, Hkv, Tp, D});
        vp = zeros_dev({B, Hkv, Tp, D});
        qp.narrow(2, 0, S).copy_(q);
        kp.narrow(2, 0, T).copy_(k);
        vp.narrow(2, 0, T).copy_(v);
        mask_pad = ::at::zeros({B, Hq, Sp, Tp}, mask_cpu.options());
        mask_pad.narrow(2, 0, S).narrow(3, 0, T).copy_(mask_cpu);
        if (Tp > T) {
          mask_pad.narrow(2, 0, S).narrow(3, T, Tp - T).fill_(-1.0e30f);
        }
      }
      ::at::Tensor out = alloc_same_device(q);
      const int64_t G = Hq / Hkv;
      bool done = true;
      for (int64_t b = 0; b < B && done; ++b) {
        for (int64_t h = 0; h < Hq && done; ++h) {
          const ::at::Tensor qb = qp.select(0, b).select(0, h);
          const ::at::Tensor kb = kp.select(0, b).select(0, h / G);
          const ::at::Tensor vb = vp.select(0, b).select(0, h / G);
          const ::at::Tensor kt = kb.transpose(0, 1);
          ::at::Tensor scores = ::at::mm(qb, kt);
          if (!scores.is_lggpu()) {
            done = false;
            break;
          }
          ::at::Tensor scores_cpu = scores.to(::at::kCPU);
          const int64_t mb = (mask_pad.size(0) == 1) ? 0 : b;
          const int64_t mh = (mask_pad.size(1) == 1) ? 0 : h;
          scores_cpu.mul_(sc);
          scores_cpu.add_(mask_pad.select(0, mb).select(0, mh));
          scores_cpu = ::at::softmax(scores_cpu, -1);
          ::at::Tensor probs = scores_cpu.to(q.device());
          ::at::Tensor ob = ::at::mm(probs, vb);
          if (!ob.is_lggpu()) {
            done = false;
            break;
          }
          out.select(0, b).select(0, h).copy_(ob.narrow(0, 0, S));
        }
      }
      if (done) {
        if (trace) {
          const double us = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
          g_fb_prof.record(
              "lggpu::gqa_attention[dev_gemm]", us, format_tensor_shape(q_in));
        }
        return out;
      }
    }
    const ::at::Tensor qc = q_in.to(::at::kCPU);
    ::at::Tensor kc = k_in.to(::at::kCPU, ::at::kFloat);
    ::at::Tensor vc = v_in.to(::at::kCPU, ::at::kFloat);
    const int64_t G = Hq / Hkv;
    if (G > 1) {
      kc = kc.unsqueeze(2).expand({B, Hkv, G, T, D}).reshape({B, Hq, T, D});
      vc = vc.unsqueeze(2).expand({B, Hkv, G, T, D}).reshape({B, Hq, T, D});
    }
    ::at::Tensor scores = ::at::matmul(qc, kc.transpose(2, 3)) * sc;
    if (bool_mask.has_value() && bool_mask->defined()) {
      scores = scores.masked_fill(
          ::at::logical_not(bool_mask->to(::at::kCPU)),
          -std::numeric_limits<float>::infinity());
    }
    if (attn_mask.has_value() && attn_mask->defined()) {
      if (attn_mask->scalar_type() == ::at::kBool) {
        scores = scores.masked_fill(
            ::at::logical_not(attn_mask->to(::at::kCPU)),
            -std::numeric_limits<float>::infinity());
      } else {
        scores = scores + attn_mask->to(::at::kCPU);
      }
    }
    ::at::Tensor probs = ::at::softmax(scores, -1);
    ::at::Tensor out_cpu = ::at::matmul(probs, vc).to(q_in.device());
    if (trace) {
      const double us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      g_fb_prof.record(
          "lggpu::gqa_attention[cpu_mask]", us, format_tensor_shape(q_in));
    }
    return out_cpu;
  }
  const ::at::Tensor q = q_in.is_contiguous() ? q_in : q_in.contiguous();
  const ::at::Tensor k = k_in.is_contiguous() ? k_in : k_in.contiguous();
  const ::at::Tensor v = v_in.is_contiguous() ? v_in : v_in.contiguous();
  ::at::Tensor out = alloc_same_device(q);
  if (kv_is_f16) {
    at::native::lsx_gqa_attention_f16kv_f32(
        q.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(k.data_ptr()),
        reinterpret_cast<const uint16_t*>(v.data_ptr()),
        out.data_ptr<float>(),
        B,
        Hq,
        Hkv,
        S,
        T_valid,
        T,
        D,
        sc,
        mask_is_causal ? 1 : 0);
  } else {
    at::native::lsx_gqa_attention_f32(
        q.data_ptr<float>(),
        k.data_ptr<float>(),
        v.data_ptr<float>(),
        out.data_ptr<float>(),
        B,
        Hq,
        Hkv,
        S,
        T_valid,
        T,
        D,
        sc,
        mask_is_causal ? 1 : 0);
  }
  return out;
}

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
    double eps) {
  if (qkvz_in.is_lggpu() || ba_in.is_lggpu() || conv_state.is_lggpu() ||
      ssm_state.is_lggpu()) {
    LggpuSyncBeforeHostRead();
  }
  TORCH_CHECK(
      qkvz_in.scalar_type() == ::at::kFloat &&
          ba_in.scalar_type() == ::at::kFloat &&
          conv_w_in.scalar_type() == ::at::kFloat &&
          dt_bias_in.scalar_type() == ::at::kFloat &&
          ssm_a_in.scalar_type() == ::at::kFloat &&
          ssm_norm_w_in.scalar_type() == ::at::kFloat &&
          conv_state.scalar_type() == ::at::kFloat &&
          ssm_state.scalar_type() == ::at::kFloat,
      "lggpu.gated_delta_net: fp32 required for all tensors");
  TORCH_CHECK(
      qkvz_in.dim() == 3 && ba_in.dim() == 3 && conv_w_in.dim() == 2 &&
          dt_bias_in.dim() == 1 && ssm_a_in.dim() == 1 &&
          ssm_norm_w_in.dim() == 1 && conv_state.dim() == 3 &&
          ssm_state.dim() == 4,
      "lggpu.gated_delta_net: invalid tensor rank");
  const int64_t B = qkvz_in.size(0);
  const int64_t S = qkvz_in.size(1);
  const int64_t Hk = n_k_heads;
  const int64_t Hv = dt_bias_in.size(0);
  const int64_t D = ssm_norm_w_in.size(0);
  const int64_t K = conv_w_in.size(1);
  const int64_t key_dim = Hk * D;
  const int64_t value_dim = Hv * D;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  TORCH_CHECK(
      Hk > 0 && Hv > 0 && D > 0 && K >= 1 && (Hv % Hk) == 0,
      "lggpu.gated_delta_net: invalid head/kernel dims");
  TORCH_CHECK(
      qkvz_in.size(2) == conv_dim + value_dim && ba_in.size(0) == B &&
          ba_in.size(1) == S && ba_in.size(2) == 2 * Hv &&
          conv_w_in.size(0) == conv_dim && ssm_a_in.size(0) == Hv &&
          conv_state.size(0) == B && conv_state.size(1) == conv_dim &&
          conv_state.size(2) == K - 1 && ssm_state.size(0) == B &&
          ssm_state.size(1) == Hv && ssm_state.size(2) == D &&
          ssm_state.size(3) == D,
      "lggpu.gated_delta_net: mismatched tensor shapes");
  TORCH_CHECK(
      conv_state.is_contiguous() && ssm_state.is_contiguous(),
      "lggpu.gated_delta_net: conv_state and ssm_state must be contiguous");

  if (B == 0 || S == 0) {
    return ::at::zeros({B, S, value_dim}, qkvz_in.options());
  }

  const ::at::Tensor qkvz =
      qkvz_in.is_contiguous() ? qkvz_in : qkvz_in.contiguous();
  const ::at::Tensor ba = ba_in.is_contiguous() ? ba_in : ba_in.contiguous();
  const ::at::Tensor conv_w =
      conv_w_in.is_contiguous() ? conv_w_in : conv_w_in.contiguous();
  const ::at::Tensor dt_bias =
      dt_bias_in.is_contiguous() ? dt_bias_in : dt_bias_in.contiguous();
  const ::at::Tensor ssm_a =
      ssm_a_in.is_contiguous() ? ssm_a_in : ssm_a_in.contiguous();
  const ::at::Tensor ssm_norm_w = ssm_norm_w_in.is_contiguous()
      ? ssm_norm_w_in
      : ssm_norm_w_in.contiguous();

  ::at::Tensor out = alloc_same_device_shape(qkvz, {B, S, value_dim});
  at::native::lsx_gated_delta_net_f32(
      qkvz.data_ptr<float>(),
      ba.data_ptr<float>(),
      conv_w.data_ptr<float>(),
      dt_bias.data_ptr<float>(),
      ssm_a.data_ptr<float>(),
      ssm_norm_w.data_ptr<float>(),
      conv_state.data_ptr<float>(),
      ssm_state.data_ptr<float>(),
      out.data_ptr<float>(),
      B,
      S,
      Hk,
      Hv,
      D,
      K,
      static_cast<float>(eps));
  return out;
}

::at::Tensor scaled_dot_product_attention_tensor(
    const ::at::Tensor& query,
    const ::at::Tensor& key,
    const ::at::Tensor& value,
    const std::optional<::at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  /* The fused attention kernels are fp32/fp16.  HF checkpoints run their dense
   * shell in bf16, so cast at the op boundary instead of letting the whole
   * attention fall back to CPU. */
  if (query.scalar_type() == ::at::kBFloat16 ||
      key.scalar_type() == ::at::kBFloat16 ||
      value.scalar_type() == ::at::kBFloat16) {
    std::optional<::at::Tensor> mask = std::nullopt;
    if (attn_mask.has_value() && attn_mask->defined())
      mask = attn_mask->to(::at::kFloat);
    return scaled_dot_product_attention_tensor(
               query.to(::at::kFloat),
               key.to(::at::kFloat),
               value.to(::at::kFloat),
               mask,
               dropout_p,
               is_causal,
               scale,
               enable_gqa)
        .to(query.options());
  }
  /* Same rule as aten's validate_sdpa_input: the two ways of asking for masking
   * are exclusive, and silently honouring one of them changes the numbers. */
  TORCH_CHECK(
      !(is_causal && attn_mask.has_value() && attn_mask->defined()),
      "_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True");
  const bool kv_ok = (key.scalar_type() == ::at::kFloat &&
                      value.scalar_type() == ::at::kFloat) ||
      (key.scalar_type() == ::at::kHalf && value.scalar_type() == ::at::kHalf);
  if (dropout_p == 0.0 && query.dim() == 4 && key.dim() == 4 &&
      value.dim() == 4 && query.scalar_type() == ::at::kFloat && kv_ok &&
      query.size(0) == key.size(0) && query.size(0) == value.size(0) &&
      query.size(3) == key.size(3) && query.size(3) == value.size(3) &&
      key.size(1) == value.size(1) && key.size(2) == value.size(2) &&
      key.size(1) > 0 && (query.size(1) % key.size(1)) == 0 &&
      (enable_gqa || query.size(1) == key.size(1))) {
    if (attn_mask.has_value() && attn_mask->defined() &&
        attn_mask->scalar_type() == ::at::kBool) {
      return gqa_attention_fused(
          query, key, value, scale, std::nullopt, attn_mask, is_causal);
    }
    return gqa_attention_fused(
        query, key, value, scale, attn_mask, std::nullopt, is_causal);
  }
  std::optional<::at::Tensor> mask_cpu = std::nullopt;
  if (attn_mask.has_value() && attn_mask->defined()) {
    mask_cpu = attn_mask->to(::at::kCPU);
  }
  return ::at::scaled_dot_product_attention(
             query.to(::at::kCPU),
             key.to(::at::kCPU),
             value.to(::at::kCPU),
             mask_cpu,
             dropout_p,
             is_causal,
             scale,
             enable_gqa)
      .to(query.device());
}

::at::Tensor weight_int4pack_mm_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    int64_t group_size) {
  return weight_int4pack_mm_bias_fused(
      x_in, w_in, s_in, std::nullopt, group_size);
}

::at::Tensor weight_int4pack_mm_bias_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    const std::optional<::at::Tensor>& bias_in,
    int64_t group_size) {
  TORCH_CHECK(
      x_in.dim() == 2 && w_in.dim() == 2 && s_in.dim() == 2,
      "weight_int4pack_mm: 2-D tensors required");
  TORCH_CHECK(
      x_in.scalar_type() == ::at::kFloat && w_in.scalar_type() == ::at::kByte &&
          s_in.scalar_type() == ::at::kFloat,
      "weight_int4pack_mm: expected fp32 x, uint8 w_packed, fp32 scales");
  const int64_t m = x_in.size(0), k = x_in.size(1), n = w_in.size(0);
  TORCH_CHECK(
      group_size > 0 && (group_size % 2) == 0 && (k % group_size) == 0,
      "weight_int4pack_mm: k must be a multiple of even group_size");
  TORCH_CHECK(
      w_in.size(1) * 2 == k && s_in.size(0) == n &&
          s_in.size(1) == k / group_size,
      "weight_int4pack_mm: shape mismatch");
  const bool has_bias = bias_in.has_value() && bias_in->defined();
  if (has_bias) {
    TORCH_CHECK(
        bias_in->dim() == 1 && bias_in->size(0) == n &&
            bias_in->scalar_type() == ::at::kFloat,
        "weight_int4pack_mm: bias must be a 1-D fp32 tensor of out_features");
  }
  const ::at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  const ::at::Tensor w = w_in.is_contiguous() ? w_in : w_in.contiguous();
  const ::at::Tensor s = s_in.is_contiguous() ? s_in : s_in.contiguous();
  const ::at::Tensor bias_t = has_bias
      ? (bias_in->is_contiguous() ? *bias_in : bias_in->contiguous())
      : ::at::Tensor();
  // The u4 pack cache keys on the weight's address, which an in-place update
  // leaves alone; the version counter is what moves.  The scale pointer is part
  // of the q4 pack key too, so a rewritten scale has to be stamped as well.
  NoteWeightVersion(w.data_ptr(), LggpuTensorVersion(w));
  NoteWeightVersion(s.data_ptr(), LggpuTensorVersion(s));
  ::at::Tensor out = x.is_lggpu() ? empty_memory_format(
                                        {m, n},
                                        ::at::kFloat,
                                        ::c10::Layout::Strided,
                                        x.device(),
                                        false,
                                        std::nullopt)
                                  : ::at::empty({m, n}, x.options());
  const float* xp = x.data_ptr<float>();
  const uint8_t* wp = w.data_ptr<uint8_t>();
  const float* sp = s.data_ptr<float>();
  // Every branch below either reads wp/sp in the row-major layout or (m == 1,
  // 2..8) hands them to the GEMV launcher that understands the packed one.  An
  // in-place int4 weight has no row-major copy, so the first branch that needs
  // it materialises one into host buffers (see the guard after the GEMV arms).
  ::at::Tensor w_host, s_host;
  float* yp = out.data_ptr<float>();
  // A tensor allocated after the pool ran out of address space is still
  // `is_lggpu()` but has no BO, and dispatching it hands the kernel a
  // pointer nobody mapped (rc=-3, no output written).  Those tensors belong on
  // the host path below, which copies them out correctly.
  const BoCtx* o_bo = BoOf(out);
  const bool all_bo = BoOf(x) != nullptr && BoOf(w) != nullptr &&
      BoOf(s) != nullptr && o_bo != nullptr;
  const uint64_t o_va = (o_bo != nullptr && !o_bo->vram_suballoc)
      ? (o_bo->va + static_cast<uint64_t>(out.storage_offset()) * 4u)
      : 0ull;
  const BoCtx* b_bo = has_bias ? BoOf(bias_t) : nullptr;
  // The MMA prefill folds the bias into its epilogue; every other arm here
  // writes a bare product, so it adds the bias itself before returning.
  const float* bp = (has_bias && b_bo != nullptr)
      ? static_cast<const float*>(b_bo->cpu) + bias_t.storage_offset()
      : nullptr;
  auto finish = [&]() -> ::at::Tensor {
    if (bp != nullptr) {
      LggpuSyncBeforeHostRead();
      AddBiasRowsInPlace(yp, bp, m, n);
    }
    return out;
  };
  if (all_bo && m == 1 && group_size == 128 && device_preferred_gemv_q4(n, k)) {
    if (LaunchGemv13Q4(n, k, wp, xp, sp, yp, o_va))
      return finish();
  } else if (
      all_bo && m >= 2 && (m <= 8 || (m <= 63 && !prefill_mma_enabled())) &&
      group_size == 128 && device_preferred_gemv_q4(n, k)) {
    int64_t k_tier = 0, n_pad = 0;
    bool launched_async = false;
    if (async_ring_enabled() && Gemv13SlotGeometry(n, k, &k_tier, &n_pad)) {
      const bool direct_y = (o_va != 0 && n == n_pad);
      const size_t slots = static_cast<size_t>(std::min<int64_t>(8, m));
      const size_t x_slot =
          ((static_cast<size_t>(k_tier + k_tier / 128) * 4u) + 63u) &
          ~size_t(63);
      const size_t y_slot =
          ((static_cast<size_t>(n_pad) * 4u) + 63u) & ~size_t(63);
      if (EnsureG7(&g_gemv7.x, &g_gemv7.x_bytes, slots * x_slot) &&
          (direct_y ||
           EnsureG7(&g_gemv7.y, &g_gemv7.y_bytes, slots * y_slot)) &&
          EnsureG7(&g_gemv7.cnt, &g_gemv7.cnt_bytes, 64u << 10)) {
        launched_async = true;
        for (int64_t r0 = 0; r0 < m; r0 += 8) {
          const int64_t chunk = std::min<int64_t>(8, m - r0);
          int64_t submitted = 0;
          bool ok_async = true;
          for (int64_t r = 0; r < chunk; ++r) {
            const int64_t row = r0 + r;
            const uint64_t row_y_va = direct_y
                ? (o_va +
                   static_cast<uint64_t>(row) * static_cast<uint64_t>(n) * 4u)
                : 0ull;
            if (!LaunchGemv13Q4Slot(
                    static_cast<unsigned>(r),
                    true,
                    false,
                    true,
                    static_cast<size_t>(r) * x_slot,
                    static_cast<size_t>(r) * y_slot,
                    static_cast<size_t>(r) * 8192u,
                    n,
                    k,
                    wp,
                    xp + row * k,
                    sp,
                    nullptr,
                    row_y_va)) {
              ok_async = false;
              break;
            }
            ++submitted;
          }
          for (int64_t r = 0; r < submitted; ++r) {
            if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(r)) != 0)
              ok_async = false;
          }
          lggpu_kcd_launch_set_slot(0);
          if (!ok_async) {
            launched_async = false;
            break;
          }
          if (!direct_y) {
            const uint8_t* yb = static_cast<const uint8_t*>(g_gemv7.y->cpu);
            for (int64_t r = 0; r < chunk; ++r) {
              std::memcpy(
                  yp + (r0 + r) * n,
                  yb + static_cast<size_t>(r) * y_slot,
                  static_cast<size_t>(n) * 4u);
            }
          }
        }
      }
    }
    if (launched_async)
      return finish();
    bool all_ok = true;
    for (int64_t r = 0; r < m; ++r) {
      const uint64_t row_y_va = o_va
          ? (o_va + static_cast<uint64_t>(r) * static_cast<uint64_t>(n) * 4u)
          : 0ull;
      if (!LaunchGemv13Q4(n, k, wp, xp + r * k, sp, yp + r * n, row_y_va)) {
        all_ok = false;
        break;
      }
    }
    if (all_ok)
      return finish();
  }
  // Reached only when the GEMV arms above did not take this call, i.e. m >= 9
  // or a failed device arm.  Everything below reads the weight as [n][k/2]
  // row-major, which an in-place weight does not have: restore it into host
  // buffers once and repoint the local pointers.  The packed BOs stay as they
  // are, so the next m == 1 step still dispatches with zero packing.
  bool w_is_storage = true;
  if (g_inplace_q4.count(w.data_ptr()) != 0) {
    const InplaceQ4& e = g_inplace_q4[w.data_ptr()];
    w_host = ::at::empty({n, k / 2}, w.options().device(::at::kCPU));
    s_host = ::at::empty({n, k / group_size}, s.options().device(::at::kCPU));
    UnpackGemv13Q4(
        static_cast<const uint8_t*>(e.w->cpu),
        n,
        k,
        w_host.data_ptr<uint8_t>());
    UnpackGemv13Scales(
        static_cast<const float*>(e.s->cpu),
        n,
        k / group_size,
        s_host.data_ptr<float>());
    wp = w_host.data_ptr<uint8_t>();
    sp = s_host.data_ptr<float>();
    // These are transient buffers, so their addresses say nothing about which
    // weight they hold: the packed-B cache must not key on them.
    w_is_storage = false;
  }
  // Turbo W4->INT8 dynamic-quantized MMA prefill (K-chunked & N-tiled
  // gemm32_k*.lgb): opt-in via lggpu.set_prefill_mma(True) or
  // LGGPU_TORCH_PREFILL_MMA=1.
  if (all_bo && m >= 9 && k >= 128 && n >= 64 && (group_size % 16) == 0 &&
      prefill_mma_enabled()) {
    // The MMA arm folds the bias itself (GPU f32 epilogue, or its host
    // dequant pass), so it does not go through finish().
    if (LaunchGemm32PrefillQ4(
            m, n, k, group_size, xp, wp, sp, yp, bp, o_va, w_is_storage)) {
      return out;
    }
  }
  // GPU prefill for Int4Linear (m >= 64): OpenMP dequant-transpose + K-chunked
  // & N-tiled LaunchFGemm32 (fp32 exact, rel ~ 1e-6).
  if (all_bo && m >= 64 && n >= 64) {
    const int64_t m_pad = ((m + 63) / 64) * 64;
    const int64_t n_pad = ((n + 63) / 64) * 64;
    if (device_preferred_fp32_gemm(m_pad, k, n_pad)) {
      const int64_t rows32 = m_pad / 32;
      const int64_t max_nb = std::max<int64_t>(1, 1024 / rows32);
      const int64_t n_tile_max = max_nb * 64;
      thread_local std::vector<float> bbuf4, acc4, tmp4;
      bool all_ok = true;
      for (int64_t n0 = 0; n0 < n && all_ok; n0 += n_tile_max) {
        const int64_t nc = std::min(n_tile_max, n - n0);
        const bool multi_k = (k > 2048);
        const size_t elems = static_cast<size_t>(m) * nc;
        if (multi_k) {
          acc4.resize(elems);
          tmp4.resize(elems);
        } else if (n0 > 0 || nc < n) {
          tmp4.resize(elems);
        }
        for (int64_t k0 = 0; k0 < k; k0 += 2048) {
          const int64_t kc = std::min<int64_t>(2048, k - k0);
          bbuf4.resize(static_cast<size_t>(kc) * nc);
          lggpu_uma_dequant_tp_i4_f32(
              wp, sp, bbuf4.data(), k, group_size, k0, kc, n0, nc);
          float* dst_c = (!multi_k && n0 == 0 && nc == n)
              ? yp
              : ((multi_k && k0 == 0) ? acc4.data() : tmp4.data());
          if (!LaunchFGemm32(m, nc, kc, xp + k0, bbuf4.data(), dst_c, k)) {
            all_ok = false;
            break;
          }
          if (multi_k && k0 > 0) {
            at::native::lsx_add_inplace_f32(
                acc4.data(), tmp4.data(), static_cast<int64_t>(elems));
          }
        }
        if (all_ok && (multi_k || n0 > 0 || nc < n)) {
          const float* src_c = multi_k ? acc4.data() : tmp4.data();
          for (int64_t r = 0; r < m; ++r) {
            std::memcpy(
                yp + r * n + n0, src_c + r * nc, static_cast<size_t>(nc) * 4u);
          }
        }
      }
      if (all_ok)
        return finish();
    }
  }
  at::native::lsx_w4a32_mm_f32(xp, wp, sp, yp, m, n, k, group_size);
  return finish();
}

::at::Tensor conv2d_int8pack_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    const std::optional<::at::Tensor>& bias_in,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw) {
  TORCH_CHECK(
      x_in.dim() == 4 && w_in.dim() == 4 && s_in.dim() == 1,
      "conv2d_int8pack: expected 4D x/w_i8 and 1D w_scale");
  TORCH_CHECK(
      x_in.scalar_type() == ::at::kFloat && w_in.scalar_type() == ::at::kChar &&
          s_in.scalar_type() == ::at::kFloat,
      "conv2d_int8pack: expected fp32 x, int8 w_i8, fp32 w_scale");
  const ::at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  const ::at::Tensor w = w_in.is_contiguous() ? w_in : w_in.contiguous();
  const ::at::Tensor s = s_in.is_contiguous() ? s_in : s_in.contiguous();
  // g_conv_i8_cache keys on the weight's address; a rewritten weight keeps it.
  // The per-channel scale is part of that entry's identity as well.
  NoteWeightVersion(w.data_ptr(), LggpuTensorVersion(w));
  NoteWeightVersion(s.data_ptr(), LggpuTensorVersion(s));
  const int64_t N = x.size(0), IC = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t OC = w.size(0), KH = w.size(2), KW = w.size(3);
  const int64_t OH = (H + 2 * ph - KH) / sh + 1;
  const int64_t OW = (W + 2 * pw - KW) / sw + 1;
  const int64_t OHW = OH * OW;
  const int64_t M_total = N * OHW;
  const int64_t K = IC * KH * KW;

  if (x.is_lggpu() && w.is_lggpu() && s.is_lggpu() && M_total >= 16 &&
      OC >= 64 && K >= 128) {
    ::at::Tensor out = empty_memory_format(
        {N, OC, OH, OW},
        ::at::kFloat,
        ::c10::Layout::Strided,
        x.device(),
        false,
        std::nullopt);
    ::at::Tensor bias_c;
    const float* bp = nullptr;
    if (bias_in.has_value() && bias_in->defined()) {
      bias_c = bias_in->is_contiguous() ? *bias_in : bias_in->contiguous();
      bp = bias_c.data_ptr<float>();
    }
    const float* inp = x.data_ptr<float>();
    const int8_t* wp = w.data_ptr<int8_t>();
    const float* sp = s.data_ptr<float>();
    float* outp = out.data_ptr<float>();

    if (LaunchGemm32Conv2d2D(
            inp,
            wp,
            sp,
            bp,
            outp,
            N,
            IC,
            OC,
            H,
            W,
            KH,
            KW,
            sh,
            sw,
            ph,
            pw,
            1,
            1,
            OH,
            OW)) {
      return out;
    }

    const int64_t band_max = std::max<int64_t>(
        64, std::min<int64_t>(2048, (8ll << 20) / std::max<int64_t>(1, K)));
    thread_local std::vector<float> col_buf, gemm_buf;
    bool all_ok = true;
    for (int64_t r0 = 0; r0 < M_total && all_ok; r0 += band_max) {
      const int64_t m_band = std::min(band_max, M_total - r0);
      col_buf.resize(static_cast<size_t>(m_band) * static_cast<size_t>(K));
      gemm_buf.resize(static_cast<size_t>(m_band) * static_cast<size_t>(OC));
      at::native::lsx_im2col_2d_f32(
          inp,
          col_buf.data(),
          IC,
          H,
          W,
          KH,
          KW,
          sh,
          sw,
          ph,
          pw,
          OH,
          OW,
          r0,
          m_band);
      all_ok = LaunchGemm32Prefill(
          m_band, OC, K, col_buf.data(), wp, sp, gemm_buf.data());
      if (all_ok) {
        lggpu_uma_col_to_nchw_bias_f32(
            gemm_buf.data(), bp, outp, OC, OHW, r0, m_band);
      }
    }
    if (all_ok)
      return out;
  }
  // Exact dequant CPU fallback for tiny shapes (e.g. conv_in / conv_out) or CPU
  // tensors
  ::at::Tensor wf =
      w.to(::at::kCPU, ::at::kFloat) * s.to(::at::kCPU).view({OC, 1, 1, 1});
  std::optional<::at::Tensor> bc = std::nullopt;
  if (bias_in.has_value() && bias_in->defined())
    bc = bias_in->to(::at::kCPU);
  return ::at::conv2d(x.to(::at::kCPU), wf, bc, {sh, sw}, {ph, pw})
      .to(x.device());
}

struct MoECand {
  float val;
  int64_t idx;
};

void SelectTopKSoftmaxRow(
    const float* row,
    int64_t E,
    int64_t top_k,
    bool softmax_before_topk,
    bool norm_topk_prob,
    int64_t* out_idx,
    float* out_w) {
  static constexpr int64_t kStackMaxE = 256;
  MoECand stack_buf[kStackMaxE];
  std::vector<MoECand> heap_buf;
  MoECand* cands = stack_buf;
  if (E > kStackMaxE) {
    heap_buf.resize(static_cast<size_t>(E));
    cands = heap_buf.data();
  }
  if (softmax_before_topk) {
    float max_all = row[0];
    for (int64_t e = 1; e < E; ++e) {
      if (row[e] > max_all)
        max_all = row[e];
    }
    float sum_all = 0.0f;
    for (int64_t e = 0; e < E; ++e) {
      const float p = std::exp(row[e] - max_all);
      cands[e] = MoECand{p, e};
      sum_all += p;
    }
    const float inv_all = (sum_all > 0.0f) ? (1.0f / sum_all) : 0.0f;
    for (int64_t e = 0; e < E; ++e)
      cands[e].val *= inv_all;
    std::partial_sort(
        cands,
        cands + top_k,
        cands + E,
        [](const MoECand& a, const MoECand& b) {
          return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
        });
    float sum_top = 0.0f;
    for (int64_t i = 0; i < top_k; ++i) {
      out_idx[i] = cands[i].idx;
      out_w[i] = cands[i].val;
      sum_top += cands[i].val;
    }
    if (norm_topk_prob && sum_top > 0.0f) {
      const float inv = 1.0f / sum_top;
      for (int64_t i = 0; i < top_k; ++i)
        out_w[i] *= inv;
    }
    return;
  }
  for (int64_t e = 0; e < E; ++e)
    cands[e] = MoECand{row[e], e};
  std::partial_sort(
      cands, cands + top_k, cands + E, [](const MoECand& a, const MoECand& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
      });
  const float max_v = cands[0].val;
  float sum_exp = 0.0f;
  for (int64_t i = 0; i < top_k; ++i) {
    out_idx[i] = cands[i].idx;
    const float ev = std::exp(cands[i].val - max_v);
    out_w[i] = ev;
    sum_exp += ev;
  }
  const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
  for (int64_t i = 0; i < top_k; ++i)
    out_w[i] *= inv;
}

std::tuple<::at::Tensor, ::at::Tensor> moe_topk_softmax_fused(
    const ::at::Tensor& logits_in,
    int64_t top_k,
    bool softmax_before_topk,
    bool norm_topk_prob) {
  TORCH_CHECK(
      logits_in.dim() == 2 && logits_in.scalar_type() == ::at::kFloat,
      "moe_topk_softmax: expected 2D float32 logits");
  const int64_t T = logits_in.size(0), E = logits_in.size(1);
  TORCH_CHECK(top_k > 0 && top_k <= E, "moe_topk_softmax: invalid top_k");
  const ::at::Tensor logits =
      logits_in.is_contiguous() ? logits_in : logits_in.contiguous();
  ::at::Tensor indices = logits.is_lggpu()
      ? empty_memory_format(
            {T, top_k},
            ::at::kLong,
            ::c10::Layout::Strided,
            logits.device(),
            false,
            std::nullopt)
      : ::at::empty({T, top_k}, logits.options().dtype(::at::kLong));
  ::at::Tensor weights = logits.is_lggpu()
      ? empty_memory_format(
            {T, top_k},
            ::at::kFloat,
            ::c10::Layout::Strided,
            logits.device(),
            false,
            std::nullopt)
      : ::at::empty({T, top_k}, logits.options().dtype(::at::kFloat));
  const float* lp = logits.data_ptr<float>();
  int64_t* ip = indices.data_ptr<int64_t>();
  float* wp = weights.data_ptr<float>();
  for (int64_t t = 0; t < T; ++t) {
    SelectTopKSoftmaxRow(
        lp + t * E,
        E,
        top_k,
        softmax_before_topk,
        norm_topk_prob,
        ip + t * top_k,
        wp + t * top_k);
  }
  return std::make_tuple(indices, weights);
}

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
    bool norm_topk_prob) {
  TORCH_CHECK(
      x_in.dim() == 2 && x_in.size(0) == 1 &&
          x_in.scalar_type() == ::at::kFloat,
      "moe_w4_decode: expected [1, D] float32 x");
  TORCH_CHECK(
      logits_in.dim() == 2 && logits_in.size(0) == 1 &&
          logits_in.scalar_type() == ::at::kFloat,
      "moe_w4_decode: expected [1, E] float32 logits");
  const int64_t D = x_in.size(1), E = logits_in.size(1);
  TORCH_CHECK(
      top_k > 0 && top_k <= E && group_size == 128,
      "moe_w4_decode: invalid top_k or group_size");
  TORCH_CHECK(
      static_cast<int64_t>(in_w.size()) == E &&
          static_cast<int64_t>(in_s.size()) == E &&
          static_cast<int64_t>(out_w.size()) == E &&
          static_cast<int64_t>(out_s.size()) == E,
      "moe_w4_decode: expert list length mismatch");
  const int64_t in_out = in_w[0].size(0);
  const int64_t inter = in_out / 2;
  TORCH_CHECK(
      in_out == inter * 2 && in_w[0].size(1) * 2 == D &&
          out_w[0].size(0) == D && out_w[0].size(1) * 2 == inter,
      "moe_w4_decode: mismatched expert weight shapes");

  const ::at::Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  const ::at::Tensor logits =
      logits_in.is_contiguous() ? logits_in : logits_in.contiguous();

  std::vector<int64_t> sel_idx(static_cast<size_t>(top_k));
  std::vector<float> sel_w(static_cast<size_t>(top_k));
  SelectTopKSoftmaxRow(
      logits.data_ptr<float>(),
      E,
      top_k,
      softmax_before_topk,
      norm_topk_prob,
      sel_idx.data(),
      sel_w.data());

  // The q4 pack cache keys on the weight address, which an in-place update of
  // an expert leaves alone.  Stamp the experts this token selects before any
  // dispatch can reuse a pack built from the previous bytes.
  for (int64_t r = 0; r < top_k; ++r) {
    const size_t e = static_cast<size_t>(sel_idx[static_cast<size_t>(r)]);
    NoteWeightVersion(in_w[e].data_ptr(), LggpuTensorVersion(in_w[e]));
    NoteWeightVersion(in_s[e].data_ptr(), LggpuTensorVersion(in_s[e]));
    NoteWeightVersion(out_w[e].data_ptr(), LggpuTensorVersion(out_w[e]));
    NoteWeightVersion(out_s[e].data_ptr(), LggpuTensorVersion(out_s[e]));
  }

  thread_local std::vector<float> h_buf, act_buf, o_buf, acc_buf;
  h_buf.resize(static_cast<size_t>(top_k * in_out));
  act_buf.resize(static_cast<size_t>(inter));
  o_buf.resize(static_cast<size_t>(D));
  acc_buf.assign(static_cast<size_t>(D), 0.0f);

  const float* xp = x.data_ptr<float>();
  const bool use_gpu_in = x.is_lggpu() && device_preferred_gemv_q4(in_out, D);
  const bool use_gpu_out = x.is_lggpu() && device_preferred_gemv_q4(D, inter);

  bool async_done = false;
  if (async_ring_enabled() && use_gpu_in && use_gpu_out && top_k <= 8) {
    bool all_dev = true;
    for (int64_t r = 0; r < top_k; ++r) {
      const size_t e = static_cast<size_t>(sel_idx[static_cast<size_t>(r)]);
      if (!in_w[e].is_lggpu() || !in_s[e].is_lggpu() || !out_w[e].is_lggpu() ||
          !out_s[e].is_lggpu()) {
        all_dev = false;
        break;
      }
    }
    int64_t k_in_tier = 0, np_in = 0, k_out_tier = 0, np_out = 0;
    if (all_dev && Gemv13SlotGeometry(in_out, D, &k_in_tier, &np_in) &&
        Gemv13SlotGeometry(D, inter, &k_out_tier, &np_out)) {
      const size_t x_in_bytes =
          static_cast<size_t>(k_in_tier + k_in_tier / 128) * 4u;
      const size_t x_out_bytes =
          static_cast<size_t>(k_out_tier + k_out_tier / 128) * 4u;
      const size_t x_slot =
          ((std::max(x_in_bytes, x_out_bytes)) + 63u) & ~size_t(63);
      const size_t y_slot =
          ((static_cast<size_t>(std::max(np_in, np_out)) * 4u) + 63u) &
          ~size_t(63);
      if (EnsureG7(&g_gemv7.x, &g_gemv7.x_bytes, 9u * x_slot) &&
          EnsureG7(&g_gemv7.y, &g_gemv7.y_bytes, 8u * y_slot) &&
          EnsureG7(&g_gemv7.cnt, &g_gemv7.cnt_bytes, 64u << 10)) {
        PrepareGemv13XTo(
            D,
            k_in_tier,
            xp,
            reinterpret_cast<float*>(
                static_cast<uint8_t*>(g_gemv7.x->cpu) + 8u * x_slot));
        std::vector<int> phase1_up(static_cast<size_t>(top_k), 0);
        std::vector<int> phase2_up(static_cast<size_t>(top_k), 0);
        bool ok = true;
        // Phase 1: submit all top_k gate_up projections onto slots 0..top_k-1
        // sharing x_slot 8
        for (int64_t r = 0; r < top_k; ++r) {
          const size_t e = static_cast<size_t>(sel_idx[static_cast<size_t>(r)]);
          if (!LaunchGemv13Q4Slot(
                  static_cast<unsigned>(r),
                  true,
                  true,
                  true,
                  8u * x_slot,
                  static_cast<size_t>(r) * y_slot,
                  static_cast<size_t>(r) * 8192u,
                  in_out,
                  D,
                  in_w[e].data_ptr<uint8_t>(),
                  xp,
                  in_s[e].data_ptr<float>(),
                  nullptr)) {
            ok = false;
            break;
          }
          phase1_up[static_cast<size_t>(r)] = 1;
        }
        // Phase 1 -> Phase 2 overlap: wait each Phase 1 slot as it completes,
        // run SiLU*up, and immediately submit its down_proj onto the same slot
        // while other Phase 1s run.
        if (ok) {
          for (int64_t r = 0; r < top_k; ++r) {
            if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(r)) != 0) {
              ok = false;
              break;
            }
            phase1_up[static_cast<size_t>(r)] = 0;
            const float* gate = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(g_gemv7.y->cpu) +
                static_cast<size_t>(r) * y_slot);
            const float* up = gate + inter;
            for (int64_t j = 0; j < inter; ++j) {
              const float g = gate[j];
              act_buf[static_cast<size_t>(j)] =
                  (g / (1.0f + std::exp(-g))) * up[j];
            }
            const size_t e =
                static_cast<size_t>(sel_idx[static_cast<size_t>(r)]);
            if (!LaunchGemv13Q4Slot(
                    static_cast<unsigned>(r),
                    true,
                    false,
                    true,
                    static_cast<size_t>(r) * x_slot,
                    static_cast<size_t>(r) * y_slot,
                    static_cast<size_t>(r) * 8192u,
                    D,
                    inter,
                    out_w[e].data_ptr<uint8_t>(),
                    act_buf.data(),
                    out_s[e].data_ptr<float>(),
                    nullptr)) {
              ok = false;
              break;
            }
            phase2_up[static_cast<size_t>(r)] = 1;
          }
        }
        // Drain all remaining in-flight Phase 1/2 dispatches.
        for (int64_t r = 0; r < top_k; ++r) {
          if (phase1_up[static_cast<size_t>(r)] ||
              phase2_up[static_cast<size_t>(r)]) {
            if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(r)) != 0)
              ok = false;
          }
        }
        lggpu_kcd_launch_set_slot(0);
        if (ok) {
          for (int64_t r = 0; r < top_k; ++r) {
            const float* yr = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(g_gemv7.y->cpu) +
                static_cast<size_t>(r) * y_slot);
            const float w_r = sel_w[static_cast<size_t>(r)];
            for (int64_t j = 0; j < D; ++j) {
              acc_buf[static_cast<size_t>(j)] += w_r * yr[j];
            }
          }
          async_done = true;
        }
      }
    }
  }

  if (!async_done) {
    bool prev_gpu_x_ready = false;
    for (int64_t r = 0; r < top_k; ++r) {
      const size_t e = static_cast<size_t>(sel_idx[static_cast<size_t>(r)]);
      const uint8_t* wp = in_w[e].data_ptr<uint8_t>();
      const float* sp = in_s[e].data_ptr<float>();
      float* hp = h_buf.data() + static_cast<size_t>(r * in_out);
      if (use_gpu_in && in_w[e].is_lggpu() && in_s[e].is_lggpu() &&
          LaunchGemv13Q4Core(in_out, D, wp, xp, sp, hp, prev_gpu_x_ready)) {
        prev_gpu_x_ready = true;
      } else {
        prev_gpu_x_ready = false;
        at::native::lsx_w4a32_mm_f32(xp, wp, sp, hp, 1, in_out, D, group_size);
      }
    }

    for (int64_t r = 0; r < top_k; ++r) {
      const float* gate = h_buf.data() + static_cast<size_t>(r * in_out);
      const float* up = gate + inter;
      for (int64_t j = 0; j < inter; ++j) {
        const float g = gate[j];
        act_buf[static_cast<size_t>(j)] = (g / (1.0f + std::exp(-g))) * up[j];
      }
      const size_t e = static_cast<size_t>(sel_idx[static_cast<size_t>(r)]);
      const uint8_t* wp = out_w[e].data_ptr<uint8_t>();
      const float* sp = out_s[e].data_ptr<float>();
      if (!use_gpu_out || !out_w[e].is_lggpu() || !out_s[e].is_lggpu() ||
          !LaunchGemv13Q4Core(
              D, inter, wp, act_buf.data(), sp, o_buf.data(), false)) {
        at::native::lsx_w4a32_mm_f32(
            act_buf.data(), wp, sp, o_buf.data(), 1, D, inter, group_size);
      }
      const float w_r = sel_w[static_cast<size_t>(r)];
      for (int64_t j = 0; j < D; ++j) {
        acc_buf[static_cast<size_t>(j)] += w_r * o_buf[static_cast<size_t>(j)];
      }
    }
  }

  ::at::Tensor out = alloc_same_device(x);
  std::memcpy(
      out.data_ptr<float>(),
      acc_buf.data(),
      static_cast<size_t>(D) * sizeof(float));
  return out;
}

::at::Tensor weight_int4pack_dx_fused(
    const ::at::Tensor& grad_out_in,
    const ::at::Tensor& w_packed_in,
    const ::at::Tensor& scales_in,
    int64_t group_size) {
  TORCH_CHECK(
      grad_out_in.dim() == 2 && w_packed_in.dim() == 2 && scales_in.dim() == 2,
      "weight_int4pack_dx: 2D tensors required");
  const int64_t m = grad_out_in.size(0), n = grad_out_in.size(1);
  const int64_t k = w_packed_in.size(1) * 2;
  TORCH_CHECK(
      w_packed_in.size(0) == n && scales_in.size(0) == n && group_size > 0 &&
          (group_size % 2) == 0 && (k % group_size) == 0 &&
          scales_in.size(1) == k / group_size,
      "weight_int4pack_dx: shape mismatch (group_size must be even)");
  const ::at::Tensor dy =
      grad_out_in.is_contiguous() ? grad_out_in : grad_out_in.contiguous();
  const ::at::Tensor wp =
      w_packed_in.is_contiguous() ? w_packed_in : w_packed_in.contiguous();
  const ::at::Tensor sp =
      scales_in.is_contiguous() ? scales_in : scales_in.contiguous();
  ::at::Tensor dx = dy.is_lggpu() ? empty_memory_format(
                                        {m, k},
                                        ::at::kFloat,
                                        ::c10::Layout::Strided,
                                        dy.device(),
                                        false,
                                        std::nullopt)
                                  : ::at::empty({m, k}, dy.options());
  const float* dyp = dy.data_ptr<float>();
  const uint8_t* wpp = wp.data_ptr<uint8_t>();
  const float* spp = sp.data_ptr<float>();
  float* dxp = dx.data_ptr<float>();
  const bool dx_mma_ok = Cfg().dx_mma;
  if (dx_mma_ok && dy.is_lggpu() && wp.is_lggpu() && sp.is_lggpu() && m >= 9 &&
      n >= 128 && k >= 64 && (group_size % 32) == 0 && (k % 32) == 0 &&
      prefill_mma_enabled() &&
      LaunchGemm32DxQ4(m, n, k, group_size, dyp, wpp, spp, dxp)) {
    return dx;
  }
  at::native::lsx_w4a32_dx_f32(dyp, wpp, spp, dxp, m, n, k, group_size);
  return dx;
}

::at::Tensor weight_int8pack_dx_fused(
    const ::at::Tensor& grad_out_in,
    const ::at::Tensor& w_i8_in,
    const ::at::Tensor& scale_in) {
  TORCH_CHECK(
      grad_out_in.dim() == 2 && w_i8_in.dim() == 2 && scale_in.dim() == 1,
      "weight_int8pack_dx: expected 2D dy/w and 1D scale");
  const int64_t m = grad_out_in.size(0), n = grad_out_in.size(1),
                k = w_i8_in.size(1);
  TORCH_CHECK(
      w_i8_in.size(0) == n && scale_in.size(0) == n,
      "weight_int8pack_dx: shape mismatch");
  const ::at::Tensor dy =
      grad_out_in.is_contiguous() ? grad_out_in : grad_out_in.contiguous();
  const ::at::Tensor wp =
      w_i8_in.is_contiguous() ? w_i8_in : w_i8_in.contiguous();
  const ::at::Tensor sp =
      scale_in.is_contiguous() ? scale_in : scale_in.contiguous();
  ::at::Tensor dx = dy.is_lggpu() ? empty_memory_format(
                                        {m, k},
                                        ::at::kFloat,
                                        ::c10::Layout::Strided,
                                        dy.device(),
                                        false,
                                        std::nullopt)
                                  : ::at::empty({m, k}, dy.options());
  const float* dyp = dy.data_ptr<float>();
  const int8_t* wpp = wp.data_ptr<int8_t>();
  const float* spp = sp.data_ptr<float>();
  float* dxp = dx.data_ptr<float>();
  const bool dx_mma_ok = Cfg().dx_mma;
  if (dx_mma_ok && dy.is_lggpu() && wp.is_lggpu() && sp.is_lggpu() && m >= 9 &&
      n >= 128 && k >= 64 && (k % 32) == 0 && prefill_mma_enabled() &&
      LaunchGemm32DxI8(m, n, k, dyp, wpp, spp, dxp)) {
    return dx;
  }
  at::native::lsx_w8a32_dx_f32(dyp, wpp, spp, dxp, m, n, k);
  return dx;
}

::at::Tensor weight_int8pack_mm_cpu_fused(
    const ::at::Tensor& x,
    const ::at::Tensor& w_i8,
    const ::at::Tensor& scale) {
  TORCH_CHECK(
      x.scalar_type() == ::at::kFloat && w_i8.scalar_type() == ::at::kChar &&
          scale.scalar_type() == ::at::kFloat,
      "weight_int8pack_mm_cpu: dtype mismatch");
  TORCH_CHECK(
      x.dim() == 2 && w_i8.dim() == 2 && scale.dim() == 1 &&
          x.size(1) == w_i8.size(1) && scale.size(0) == w_i8.size(0),
      "weight_int8pack_mm_cpu: shape mismatch");
  const ::at::Tensor xc = x.is_contiguous() ? x : x.contiguous();
  const ::at::Tensor wc = w_i8.is_contiguous() ? w_i8 : w_i8.contiguous();
  const ::at::Tensor sc = scale.is_contiguous() ? scale : scale.contiguous();
  const int64_t m = xc.size(0), n = wc.size(0), k = xc.size(1);
  ::at::Tensor out = ::at::empty({m, n}, xc.options());
  if (m > 0 && n > 0 && k > 0) {
    at::native::lsx_w8a32_mm_f32(
        xc.data_ptr<float>(),
        wc.data_ptr<int8_t>(),
        sc.data_ptr<float>(),
        out.data_ptr<float>(),
        m,
        n,
        k);
  }
  return out;
}

} // namespace at::native::lggpu
